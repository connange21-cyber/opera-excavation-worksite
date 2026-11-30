"""FEE pivot reward and child-policy interface under controlled tracked-chassis poses."""

import io
import math
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

import torch

from Experiments.IsaacPivot import train as trainer
from Experiments.IsaacPivot.test_drive_task import NavigationWorld
from Experiments.IsaacPivot.test_move_task import FixedExpert
from .tasks import FeeMove


class HeadingWorld(NavigationWorld):
    def __init__(self, count):
        super().__init__(count)
        self.tail = torch.zeros(count, 7)
        self.teeth = torch.zeros(count)
        self.rear = torch.zeros(count)
        self.speed = torch.zeros(count)

    def snapshot(self):
        state = super().snapshot()
        state["base_quat"] = self.pose.clone()
        state["teeth_grounded"] = self.teeth.clone()
        state["rear_grounded"] = self.rear.clone()
        state["rear_supported"] = self.rear.bool() & ~self.teeth.bool()
        state["bucket_grounded"] = self.rear.bool() | self.teeth.bool()
        state["side_tilt_deg"] = torch.full_like(self.rear, 27.)
        state["angular_velocity"][:, 2] = self.speed
        return state

    def set_heading(self, degrees):
        half_yaw = torch.deg2rad(torch.as_tensor(degrees, dtype=torch.float64)) / 2
        self.pose[:, 0] = half_yaw.cos()
        self.pose[:, 3] = -half_yaw.sin()


def marker(degrees, distance=6.):
    angle = torch.deg2rad(torch.as_tensor(degrees, dtype=torch.float64))
    return torch.stack((distance * angle.cos(), -distance * angle.sin(), torch.zeros_like(angle)), dim=-1)


class FeeHeadingTest(unittest.TestCase):
    def build(self, count, seconds=5.):
        world = HeadingWorld(count)
        args = trainer.arguments(["--fee", "--step", "2-1", "--envs", str(count), "--device", "cpu",
                                  "--seconds", str(seconds)])
        task = trainer.make_task(world, args)
        task.reset(count)
        return task, world

    def start_at(self, task, world, headings, goals):
        world.set_heading(headings)
        task.s = world.snapshot()
        task.cut[:] = goals
        task._start_settled(torch.arange(len(headings)))

    def test_both_boundaries_and_timeout(self):
        task, world = self.build(4, seconds=2.)
        self.start_at(task, world, [179.75, -179.75, 179.75, -179.75],
                      marker([-179.75, 179.75, -179.749, 179.749]))
        world.teeth[:2] = 1
        world.rear[:] = 1
        world.speed[:] = 3.
        world.applied_drive[:] = 1
        for _ in range(9):
            _, rewards, done = task.step(task.brake)
            self.assertFalse(done.any())
            self.assertFalse(rewards.any())
        _, rewards, done = task.step(task.brake)
        self.assertTrue(done.all())
        self.assertEqual(task.success.tolist(), [True, True, False, False])
        self.assertEqual(rewards.tolist(), [1., 1., 0., 0.])
        self.assertEqual(task.success_reason, "heading_aligned")
        torch.testing.assert_close(task.time, torch.full((4,), 2.))
        torch.testing.assert_close(task.heading_hold_s, torch.tensor([2., 2., 0., 0.]))
        _, rewards, done = task.step(task.brake)
        self.assertTrue((rewards == 0).all() and not done.any())

    def test_live_target_and_no_upper_swing_or_coincident_reward(self):
        task, world = self.build(3)
        self.start_at(task, world, [0., 0., 0.], torch.tensor([1., -1., 0.]))
        task.goal_yaw.zero_()  # fixed reference still points along +X
        world.joints[:, 3] = math.radians(45)
        world.position[1] = task.target[1]
        world.position[2] = torch.tensor([20., -1., 0.])  # invalid lane
        obs, rewards, done = task.step(task.brake)
        self.assertEqual(rewards.tolist(), [0., 0., 0.])
        self.assertEqual(done.tolist(), [False, False, True])
        self.assertTrue(task.unstable[2])
        self.assertAlmostEqual(task.error[0].item(), 45.)
        self.assertAlmostEqual(task.error[1].item(), 180.)
        torch.testing.assert_close(obs[0, [2, 3, 8, 9]], torch.tensor([2**-.5, 2**-.5, 1., 2**-.5]))
        torch.testing.assert_close(obs[1, [2, 3, 8, 9]], torch.tensor([0., -1., 0., -1.]), atol=1e-6, rtol=0)
        world.position[0, 1] = -1  # now the live bearing, unlike the preceding tick, is zero
        world.position[1] = 0.  # return from the undefined marker to the same 45° bearing
        _, rewards, done = task.step(task.brake)
        self.assertEqual(rewards.tolist(), [1., 0., 0.])
        self.assertFalse(done.any())
        # Entering the singularity must also interrupt an in-progress alignment hold.
        world.position[0] = task.target[0]
        _, rewards, _ = task.step(task.brake)
        self.assertEqual(task.heading_hold_ticks[0].item(), 0)
        self.assertFalse(rewards.any())
        world.position[0] = 0.
        _, rewards, _ = task.step(task.brake)
        self.assertEqual(rewards.tolist(), [-1., 0., 0.])

    def test_reversals_cancel_and_terminal_tick_adds_both_rewards(self):
        task, world = self.build(2, seconds=10.)
        self.start_at(task, world, [0., 0.], marker([40., -20.]))
        world.set_heading([10., -10.])
        _, reward, _ = task.step(task.brake)
        torch.testing.assert_close(reward, torch.tensor([.25, .5]))
        world.set_heading([0., 0.])
        _, reward, _ = task.step(task.brake)
        torch.testing.assert_close(reward, torch.tensor([-.25, -.5]))
        torch.testing.assert_close(task.reward_sum, torch.zeros(2))
        world.set_heading([-60., 0.])
        _, reward, _ = task.step(task.brake)
        torch.testing.assert_close(reward, torch.tensor([-1.5, 0.]))
        world.set_heading([0., 0.])
        _, reward, _ = task.step(task.brake)
        torch.testing.assert_close(reward, torch.tensor([1.5, 0.]))

        with patch("Experiments.IsaacPivot.task.DECIMATION", 1):
            world.set_heading([39.6, 0.])
            for _ in range(99):
                _, _, done = task.step(task.brake)
                self.assertFalse(done.any())
            self.assertEqual(task.heading_hold_ticks.tolist(), [99, 0])
            world.set_heading([39., 0.])
            task.step(task.brake)
            self.assertEqual(task.heading_hold_ticks.tolist(), [0, 0])
            world.set_heading([39.6, 0.])
            for _ in range(99):
                _, _, done = task.step(task.brake)
                self.assertFalse(done.any())
            world.set_heading([39.9, 0.])
            _, reward, done = task.step(task.brake)
            self.assertEqual(done.tolist(), [True, False])
            torch.testing.assert_close(reward, torch.tensor([1. + .3 / 40., 0.]))
            torch.testing.assert_close(task.reward_sum, torch.tensor([1. + 39.9 / 40., 0.]))
            _, reward, done = task.step(task.brake)
            self.assertFalse(done.any() or reward.any())
        task.reset_lanes(torch.tensor([0]))
        self.assertEqual(task.heading_hold_ticks.tolist(), [0, 0])
        self.assertTrue(torch.isnan(task.last_valid_error[0]))
        for _ in range(3):  # replacement lane captures its own random baseline after settling
            task.step(task.brake)
        self.assertTrue(torch.isfinite(task.last_valid_error[0]))
        torch.testing.assert_close(task.last_valid_error[0], task.initial[0].abs())
        self.assertEqual(task.reward_sum[0].item(), 0.)
        self.assertAlmostEqual(task.initial[1].item(), -20., places=4)

    def test_first_valid_bearing_and_small_initial_error_floor(self):
        task, world = self.build(2)
        goals = marker([0., .2])
        goals[0] = 0.
        self.start_at(task, world, [0., 0.], goals)
        self.assertTrue(torch.isnan(task.last_valid_error[0]))
        world.set_heading([0., -.2])
        task.target[0] = marker(40.)
        _, reward, _ = task.step(task.brake)
        torch.testing.assert_close(reward, torch.tensor([0., -.4]))
        torch.testing.assert_close(task.initial, torch.tensor([40., .2]))

    def test_trainer_selection_and_spawn(self):
        self.assertEqual(trainer.arguments(["--fee"]).step, "2-1")
        self.assertEqual(trainer.arguments([]).step, "2-2")
        for step in ("2-2", "2-3"):
            with self.subTest(step=step), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                trainer.arguments(["--fee", "--step", step])
            self.assertEqual(trainer.arguments(["--step", step]).step, step)
        task, world = self.build(32)
        torch.testing.assert_close(task.target, task.cut, atol=3e-6, rtol=1e-6)
        self.assertTrue(((task.initial.abs() >= 12) & (task.initial.abs() <= 180)).all())
        self.assertTrue((task.initial > 0).any() and (task.initial < 0).any())
        for degrees in (-35., 35.):
            flags = ["--fee", "--step", "2-1", "--device", "cpu", "--envs", "2", "--goal", str(degrees)]
            signed_task = trainer.make_task(HeadingWorld(2), trainer.arguments(flags))
            signed_task.reset(2)
            torch.testing.assert_close(signed_task.initial, torch.full((2,), degrees))

    def test_legacy_landing_measurement_does_not_add_reward(self):
        task, world = self.build(1)
        world.direct_tracks = True
        world.track_turn = torch.ones(1)
        self.start_at(task, world, [0.], marker([40.]))
        world.set_heading([37.])
        obs, reward, done = task.step(task.brake)
        self.assertGreater(obs[0, 22].item(), 0.)
        self.assertFalse(done.item())
        self.assertAlmostEqual(reward.item(), 37. / 40., places=5)
        _, reward, _ = task.step(task.brake)
        self.assertEqual(reward.item(), 0.)

    def test_only_move_pivot_expert_reads_current_marker_in_all_bearing_slots(self):
        world = HeadingWorld(2)
        pivot = FixedExpert(1)
        task = FeeMove(world, 2, "cpu", 10., "unity", 42, FixedExpert(0), pivot)
        obs = task.reset(2)
        world.set_heading([0., 0.])
        task.s = world.snapshot()
        task.target[:] = marker([90., -90.])
        task.last_option[:] = 1  # goal_yaw keeps the earlier captured reference for the manager
        task.step(torch.tensor([1, 1]))
        self.assertEqual(len(pivot.calls), task.primitive_steps)
        torch.testing.assert_close(pivot.calls[0][:, [2, 3, 8, 9]],
                                   torch.tensor([[1., 0., 1., 0.], [-1., 0., -1., 0.]]),
                                   atol=1e-6, rtol=0.)
        torch.testing.assert_close(task.expert_observations(obs, torch.tensor([0]), 0), obs[:1])


if __name__ == "__main__":
    unittest.main()
