"""Check the two action cadences and the navigation option handoff without Isaac Sim."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from .move_task import MoveTask
from .policy import WorksitePolicy, save_unity
from .test_continuous_training import FlatTestWorld
from . import train as runner


class ParkedWorld(FlatTestWorld):
    def snapshot(self):
        state = super().snapshot()
        state["base_position"] = torch.zeros_like(state["base_position"])
        return state


class FixedExpert(torch.nn.Module):
    def __init__(self, action):
        super().__init__()
        self.action = action
        self.calls = []

    def forward(self, obs):
        self.calls.append(obs.detach().clone())
        logits = obs.new_zeros((len(obs), 27))
        logits[:, self.action] = 1
        return logits, obs.new_zeros(len(obs))


class MoveTaskTest(unittest.TestCase):
    def test_saved_manager_replays_with_its_own_frozen_children(self):
        with TemporaryDirectory() as tmp, patch.object(runner, "WORKSITE_RUNS", Path(tmp) / "runs"):
            root = Path(tmp)
            drive = save_unity(root / "drive.bin", WorksitePolicy("drive"), 28)
            pivot = save_unity(root / "pivot.bin", WorksitePolicy("pivot"), 52)
            flags = ["--step", "3-1", "--envs", "1", "--episodes", "1", "--seconds", ".2", "--device", "cpu"]
            args = runner.arguments(flags + ["--drive-policy", str(drive), "--pivot-policy", str(pivot)])
            run = runner.train(ParkedWorld(1), args)
            for stage, src in (("drive", drive), ("pivot", pivot)):
                self.assertEqual((run / "children" / stage / "policy.bin").read_bytes(), src.read_bytes())
                src.unlink()
            for manager in (run / "policy.bin", run / "checkpoints/episode-1/policy.bin"):
                args = runner.arguments(flags + ["--preview", str(manager)])
                self.assertEqual(args.drive_policy, run / "children/drive/policy.bin")
                self.assertEqual(args.pivot_policy, run / "children/pivot/policy.bin")
                self.assertEqual(runner.preview(ParkedWorld(1), args)[0], 1)

    def test_option_handoff_uses_same_machine_and_children_tick_five_times(self):
        world = ParkedWorld(2)
        drive, pivot = FixedExpert(9), FixedExpert(7)
        task = MoveTask(world, 2, "cpu", 10, "native", 42, drive, pivot)
        task.reset(2)
        task.step(torch.tensor([0, 1]))
        self.assertEqual((len(drive.calls), len(pivot.calls)), (5, 5))
        self.assertEqual(world.separate_travel_and_swing.tolist(), [False, True])
        task.step(torch.tensor([1, 1]))
        # New pivot starts with its own zero clock. The continuing expert keeps its one-second history.
        torch.testing.assert_close(pivot.calls[5][:, 20], torch.tensor([0., 1 / 35]))
        self.assertEqual(len(world.resets), 1)
        torch.testing.assert_close(task.time, torch.full((2,), 2.0))

    def test_parked_stop_and_partial_reset_do_not_generate_unselected_options(self):
        world = ParkedWorld(2)
        drive, pivot = FixedExpert(0), FixedExpert(7)
        task = MoveTask(world, 2, "cpu", 9, "native", 42, drive, pivot)
        task.reset(2)
        task.cut[0, :2] = task.s["base_position"][0, :2]
        _, reward, done = task.step(torch.tensor([0, 0]))
        self.assertEqual(done.tolist(), [True, False])
        self.assertEqual(reward.tolist(), [1.0, 0.0])
        self.assertAlmostEqual(task.time[0].item(), 0.5, places=5)
        task.reset_lanes(torch.tensor([0]))
        _, reward, done = task.step(torch.tensor([1, 0]))
        self.assertEqual(len(pivot.calls), 0)
        self.assertEqual(done.tolist(), [False, False])
        self.assertEqual(reward.tolist(), [0., 0.])
        self.assertTrue(task.active.all())
        torch.testing.assert_close(task.time, torch.tensor([0., 2.]))
        self.assertEqual(world.resets[-1][1], [0])

    def test_all_lanes_reset_without_running_stale_manager_actions(self):
        world = ParkedWorld(2)
        drive, pivot = FixedExpert(0), FixedExpert(7)
        task = MoveTask(world, 2, "cpu", 0.4, "native", 42, drive, pivot)
        task.reset(2)
        _, _, done = task.step(torch.tensor([0, 1]))
        self.assertTrue(done.all())
        self.assertAlmostEqual(task.last_step_duration, 0.4)
        task.reset_lanes(torch.arange(2))
        _, reward, done = task.step(torch.tensor([1, 1]))
        self.assertEqual((len(drive.calls), len(pivot.calls)), (2, 2))
        self.assertAlmostEqual(task.last_step_duration, 0.6)
        self.assertTrue(task.active.all())
        self.assertFalse(done.any())
        self.assertEqual(reward.tolist(), [0., 0.])
        self.assertEqual(task.time.tolist(), [0., 0.])


if __name__ == "__main__":
    unittest.main()
