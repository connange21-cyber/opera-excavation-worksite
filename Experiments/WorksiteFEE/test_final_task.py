"""Integration contracts for the 5-1 manager and its saved children."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from Experiments.IsaacPivot.policy import FINAL_OBSERVATIONS, WorksitePolicy, save_unity
from Experiments.IsaacPivot.soil_task_model import WorksiteSoil
from Experiments.IsaacPivot.test_move_task import FixedExpert
from Experiments.IsaacPivot.test_soil_task import SoilTestWorld
from Experiments.IsaacPivot.train import CHILDREN, arguments
from .fee_model import DEFAULT_SETTINGS
from .final_task import FeeFinal


class FinalTaskTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def task(self, count):
        world = SoilTestWorld(count)
        world.map_scale = 2
        world.settings = {}
        world.tail = torch.zeros((count, 7))
        experts = dict(zip(CHILDREN["final"], (FixedExpert(i) for i in (0, 5, 9, 27, 6))))
        terrain = WorksiteSoil(count, "cpu", map_scale=2, zone_area_scale=8., zone_min_gap_m=5.)
        with patch.object(FeeFinal, "create_soil", return_value=terrain):
            task = FeeFinal(world, count, "cpu", 120., "unity", 42, experts)
        return task, world

    def test_scaled_layout_keeps_zones_five_metres_apart_and_dispatches_both_options(self):
        task, world = self.task(16)
        obs = task.reset(16)
        self.assertEqual(obs.shape, (16, FINAL_OBSERVATIONS))
        self.assertTrue(torch.isfinite(obs).all())
        self.assertEqual(task.soil.height.shape[-2:], (256, 256))
        self.assertAlmostEqual(task.soil.box_width, 5.8 * 2 ** .5)
        clearance = ((task.cut[:, :2] - task.fill[:, :2]).abs() - task.soil.box_width).clamp_min(0.).norm(dim=1)
        self.assertTrue((clearance >= 5.).all())
        torch.testing.assert_close((task.staging_a[:, :2] - task.cut[:, :2]).norm(dim=1),
                                   torch.full((16,), 3.65))
        with patch.object(task.soil, "step"):
            task.step(torch.tensor([0, 1] * 8))
        self.assertEqual(world.last_action.tolist(), [9, 6] * 8)
        self.assertEqual(task.observation().shape[1], FINAL_OBSERVATIONS)

    def test_handoff_keeps_clock_and_scoring_requires_a_soil_deposited_after_handoff(self):
        task, world = self.task(2)
        self.assertAlmostEqual(task.dump_handoff_min_m3, .060)
        task.reset(2)
        task.time[:] = 7.
        task.soil.payload_a_m3[:] = .060
        task.soil.retained_a_in_b_m3[:] = .012
        task._start_dump(torch.tensor([0]))
        self.assertEqual(task.time.tolist(), [7., 7.])
        with patch.object(task.soil, "step"):
            task.step(torch.ones(2, dtype=torch.long))
        self.assertEqual(world.last_action.tolist(), [5, 6])
        task.soil.net_fill_m3[:] = .2
        task.soil.retained_a_in_b_m3[1] = .054
        _, success = task._task_reward(False)
        self.assertEqual(success.tolist(), [False, False])
        task.soil.retained_a_in_b_m3[0] = .054
        _, success = task._task_reward(False)
        self.assertEqual(success.tolist(), [True, False])
        self.assertEqual(task.handoffs.tolist(), [1, 0])

    def test_checkpoint_reuses_all_five_frozen_children(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "fee-settings.json").write_bytes(DEFAULT_SETTINGS.read_bytes())
            for child in CHILDREN["final"]:
                save_unity(root / "children" / child / "policy.bin", WorksitePolicy(child, fee=True), 10)
            path = save_unity(root / "checkpoints/episode-2/policy.bin", WorksitePolicy("final", fee=True), 2)
            for mode in ("--resume", "--preview"):
                args = arguments(["--fee", "--step", "5-1", mode, str(path)])
                self.assertEqual(args.fee_settings, (root / "fee-settings.json").resolve())
                for child in CHILDREN["final"]:
                    self.assertEqual(getattr(args, child + "_policy"),
                                     (root / "children" / child / "policy.bin").resolve())
