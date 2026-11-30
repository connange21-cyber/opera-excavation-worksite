"""CPU regression for continuous collection. No Isaac installation or GPU is required."""

import csv
import io
import math
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from . import train as trainer
from .policy import PivotPolicy, load_unity, save_unity


class FlatTestWorld:
    """Four excavators leave the map early. All others stay grounded until timeout."""

    def __init__(self, count):
        self.count = count
        self.ages = torch.zeros(count, dtype=torch.long)
        self.tick = 0
        self.resets = []
        self.pose = torch.zeros(count, 4)
        self.pose[:, 0] = 1
        self.joints = torch.zeros(count, 4)

    def reset(self, indices=None, yaw_deg=None, joints_deg=None):
        ids = torch.arange(self.count) if indices is None else torch.as_tensor(indices)
        self.ages[ids] = 0
        self.resets.append((self.tick, ids.tolist()))
        half = torch.deg2rad(-yaw_deg) / 2
        self.pose[ids, 0] = half.cos()
        self.pose[ids, 3] = half.sin()
        self.joints[ids] = torch.deg2rad(joints_deg)
        return self.snapshot()

    def step(self, actions, duration):
        self.tick += 1
        self.ages += 1
        return self.snapshot()

    def snapshot(self):
        pos = torch.zeros(self.count, 3)
        # Allow the same 30 settling ticks as the real task on every restart.
        pos[:4, 0] = torch.where(self.ages[:4] > 30, 15.0, 0.0)
        zero = torch.zeros(self.count)
        state = dict.fromkeys(
            ("swing_command", "drive", "front_raised", "front_clearance", "side_tilt_deg",
             "teeth_grounded", "rear_supported"), zero
        )
        state.update(base_position=pos, base_quat=self.pose, linear_velocity=pos * 0,
                     angular_velocity=pos * 0, tip_position=pos, joint_position=self.joints,
                     joint_velocity=self.joints * 0, joint_target=self.joints,
                     grounded_count=zero + 6, bucket_grounded=zero + 1, rear_grounded=zero + 1)
        return state


class ContinuousTrainingTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_milestones_and_lane_reuse_with_512_environments(self):
        world = FlatTestWorld(512)

        # Count transitions fed to the real PPO update, including a final partial rollout.
        num_transitions = 0
        update = trainer.ppo_update

        def counted_update(policy, optimizer, rows, tail, args):
            nonlocal num_transitions
            num_transitions += sum(int(row[-1].sum()) for row in rows)
            return update(policy, optimizer, rows, tail, args)

        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = save_unity(root / "start.bin", PivotPolicy(), 4000)
            args = trainer.arguments([
                "--device", "cpu", "--resume", str(source), "--envs", "512",
                "--episodes", "527", "--seconds", "2", "--save-every", "100",
                "--rollout", "4", "--minibatch", "512", "--epochs", "1",
            ])
            with patch.object(trainer, "RUNS", root), patch.object(trainer, "ppo_update", counted_update):
                with redirect_stdout(io.StringIO()):
                    out = trainer.train(world, args)
            with (out / "episodes.csv").open(newline="", encoding="utf-8") as file:
                records = list(csv.DictReader(file))
            self.assertEqual([int(r["episode"]) for r in records], list(range(4001, 4528)))

            self.assertEqual(world.resets[0], (0, list(range(512))))
            tick, ids = world.resets[1]
            self.assertEqual(ids, list(range(4)))
            self.assertEqual(tick, 40)  # 30 settling ticks + first 10-tick decision
            self.assertEqual(sum(len(ids) for _, ids in world.resets), 527)
            self.assertTrue(any(r["end"] == "timeout" for r in records))
            self.assertTrue(any(r["end"] == "unstable" for r in records))
            expected_transitions = 0
            for record in records:
                seconds = float(record["elapsed_s"])
                self.assertAlmostEqual(seconds, 2.0 if record["end"] == "timeout" else 0.02, places=4)
                expected_transitions += math.ceil(seconds / 0.2 - 1e-4)
            self.assertEqual(num_transitions, expected_transitions)

            checkpoints = (out / "checkpoints").glob("episode-*/policy.bin")
            counts = sorted(load_unity(path, PivotPolicy()) for path in checkpoints)
            self.assertEqual(counts, [4100, 4200, 4300, 4400, 4500, 4527])
            self.assertEqual(load_unity(out / "policy.bin", PivotPolicy()), 4527)

    def test_all_lanes_can_settle_together(self):
        world = FlatTestWorld(3)
        args = trainer.arguments([
            "--device", "cpu", "--envs", "3", "--episodes", "7",
            "--seconds", "2", "--save-every", "2", "--epochs", "1",
        ])
        with TemporaryDirectory() as folder, patch.object(trainer, "RUNS", Path(folder)):
            with redirect_stdout(io.StringIO()):
                out = trainer.train(world, args)
            with (out / "episodes.csv").open(newline="", encoding="utf-8") as file:
                records = list(csv.DictReader(file))
            self.assertEqual([int(r["episode"]) for r in records], list(range(1, 8)))
            self.assertTrue(all(r["end"] == "unstable" for r in records))
            self.assertEqual([len(ids) for _, ids in world.resets], [3, 3, 1])


if __name__ == "__main__":
    unittest.main()
