import io
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import math
import unittest

import torch

from Experiments.IsaacPivot.policy import HEADER, WorksitePolicy, load_unity, save_unity
from Experiments.IsaacPivot.train import arguments
from .rig import state_tail


class FeePolicyContract(unittest.TestCase):
    def test_merged_dump_step_loads_existing_policy_and_bundled_scoop(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp) / "4B-2" / "prior-run"
            old_dump = save_unity(run / "checkpoints/episode-20/policy.bin", WorksitePolicy("dump", fee=True), 20)
            scoop = save_unity(run / "children/scoop/policy.bin", WorksitePolicy("scoop", fee=True), 15)
            for mode in ("--resume", "--preview"):
                args = arguments(["--fee", "--step", "4B-1", mode, str(old_dump)])
                self.assertEqual((args.stage, args.phase, args.scoop_policy), ("dump", 1, scoop))
            with redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit):
                arguments(["--fee", "--step", "4B-2", "--preview", str(old_dump)])
            self.assertIn("--step 4B-1", error.getvalue())

    def test_unity_round_trip_for_all_five_stages(self):
        with TemporaryDirectory() as tmp:
            for index, stage in enumerate(("drive", "pivot", "move", "scoop", "dump")):
                with self.subTest(stage=stage):
                    original = WorksitePolicy(stage, fee=True)
                    with torch.no_grad():
                        original.output.weight.normal_()
                    path = save_unity(Path(tmp) / (stage + ".bin"), original, 101)
                    header = HEADER.unpack_from(path.read_bytes())
                    actions = 2 if stage == "move" else 29
                    self.assertEqual(header, (0x46574540 + index, 165, 101, 0, 1, actions))
                    loaded = WorksitePolicy(stage, fee=True)
                    self.assertEqual(load_unity(path, loaded), 101)
                    obs = torch.randn(3, 165)
                    torch.testing.assert_close(loaded(obs), original(obs))
                    with self.assertRaisesRegex(ValueError, "158 inputs"):
                        load_unity(path, WorksitePolicy(stage))

    def test_signed_chassis_frame_and_observation_clipping(self):
        # Chassis points toward world +Y, so world +X is chassis right.
        h = math.sqrt(.5)
        world = SimpleNamespace(snap={"base_quat": torch.tensor([[h, 0., 0., h]])})
        signals = dict(joint_torque_nm=torch.tensor([[1e5, -2.5e4, 1e5, 1.6e6]]),
                       blade_measured_force_w=torch.tensor([[5e4, 1e5, -2e5]]))
        torch.testing.assert_close(state_tail(world, signals),
                                   torch.tensor([[1., -1., 1., .5, 1., -.5, -1.]]))
