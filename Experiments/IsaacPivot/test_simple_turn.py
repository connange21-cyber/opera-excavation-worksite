"""Single-physics-tick checks for the optional 2-2 turn-and-stop reward."""

import math
import unittest
from unittest.mock import patch

import torch

from . import task as tasks
from .test_pivot_phases import PivotFixture


class TurnFixture(PivotFixture):
    def __init__(self):
        super().__init__()
        self.drive = 0
        self.speed_y = 0.0
        self.yaw_rate_deg = 0.0
        self.side_tilt = 0.0
        self.outside = False

    def snapshot(self):
        state = super().snapshot()
        state["drive"] = torch.tensor([self.drive])
        state["linear_velocity"][0, 1] = self.speed_y
        state["angular_velocity"][0, 2] = math.radians(self.yaw_rate_deg)
        state["side_tilt_deg"] = torch.tensor([self.side_tilt])
        if self.outside:
            state["base_position"][0, 0] = 15
        return state


class SimpleTurnTest(unittest.TestCase):
    def make_task(self, goal="35", seconds=60, simple=True):
        world = TurnFixture()
        task = tasks.PivotTask(world, 1, "cpu", seconds, goal, 11, simple_turn_test=simple)
        task.reset(1)
        return task, world

    def test_success_at_both_signed_boundaries_only_after_100_ticks(self):
        for goal in (-35, 35):
            with self.subTest(goal=goal):
                task, world = self.make_task(str(goal))
                # Start at target +/- 0.501 deg, then move exactly onto its tolerance boundary.
                world.rotation_deg = math.copysign(34.499, goal)
                _, reward, done = task.step(task.brake)
                self.assertEqual(task.turn_stop_seconds.item(), 0)
                world.rotation_deg = math.copysign(34.5, goal)
                world.speed_y = .10
                world.yaw_rate_deg = -3.
                with patch.object(tasks, "DECIMATION", 1):
                    for _ in range(99):
                        obs, reward, done = task.step(task.brake)
                        self.assertFalse(done.item())
                        self.assertEqual(reward.item(), 0)
                    self.assertAlmostEqual(task.turn_stop_seconds.item(), 1.98, places=5)
                    self.assertEqual(obs[0, 22].item(), 0)  # preserves the landing observation
                    _, reward, done = task.step(task.brake)
                    self.assertTrue(done.item() and task.success.item())
                    self.assertEqual(reward.item(), 1)
                    _, reward, done = task.step(task.brake)
                    self.assertFalse(done.item())
                    self.assertEqual(reward.item(), 0)
                    self.assertAlmostEqual(task.turn_stop_seconds.item(), 2., places=5)

    def test_any_violation_restarts_the_continuous_stop_interval(self):
        task, world = self.make_task()
        world.rotation_deg = 35
        for attribute, invalid in (("rotation_deg", 34.49), ("drive", -1), ("speed_y", -.101),
                                   ("yaw_rate_deg", 3.01)):
            with self.subTest(attribute=attribute):
                original = getattr(world, attribute)
                for _ in range(9):
                    task.step(task.brake)
                self.assertAlmostEqual(task.turn_stop_seconds.item(), 1.8, places=5)
                setattr(world, attribute, invalid)
                with patch.object(tasks, "DECIMATION", 1):
                    _, reward, done = task.step(task.brake)
                self.assertEqual(task.turn_stop_seconds.item(), 0)
                self.assertFalse(done.item())
                self.assertEqual(reward.item(), 0)
                setattr(world, attribute, original)

    def test_only_teeth_and_success_contribute_including_terminal_tick(self):
        task, world = self.make_task()
        world.rear = True
        world.side_tilt = 30
        _, reward, _ = task.step(task.brake)
        self.assertEqual(reward.item(), 0)
        world.rotation_deg = 12
        _, reward, _ = task.step(task.brake)
        self.assertGreater(task.turn.item(), 0)  # measured, but earns no partial credit
        self.assertEqual(reward.item(), 0)
        world.teeth = True
        for _ in range(2):
            _, reward, _ = task.step(task.brake)
            self.assertAlmostEqual(reward.item(), -.02)
        world.teeth = False
        world.rotation_deg = 35
        for _ in range(9):
            _, reward, _ = task.step(task.brake)
            self.assertEqual(reward.item(), 0)
        world.teeth = True
        _, reward, done = task.step(task.brake)
        self.assertTrue(done.item() and task.success.item())
        self.assertAlmostEqual(reward.item(), .98, places=5)
        self.assertAlmostEqual(task.teeth_contact_seconds.item(), .6, places=5)
        self.assertAlmostEqual(task.reward_sum.item(), .94, places=5)
        task.reset_lanes([0])
        for _ in range(tasks.SETTLE_DECISIONS):
            task.step(task.brake)
        self.assertEqual(task.teeth_contact_seconds.item(), 0)
        self.assertEqual(task.turn_stop_seconds.item(), 0)

    def test_timeout_and_failure_take_effect_on_the_actual_tick(self):
        task, world = self.make_task(seconds=1.98)
        world.rotation_deg = 35
        world.teeth = True
        for _ in range(10):
            _, _, done = task.step(task.brake)
        self.assertTrue(done.item())
        self.assertFalse(task.success.item() or task.unstable.item())
        self.assertAlmostEqual(task.reward_sum.item(), -.198, places=5)

        task, world = self.make_task()
        world.rotation_deg = 35
        with patch.object(tasks, "DECIMATION", 1):
            for _ in range(99):
                task.step(task.brake)
            world.outside = world.teeth = True
            _, reward, done = task.step(task.brake)
        self.assertTrue(done.item() and task.unstable.item())
        self.assertFalse(task.success.item())
        self.assertAlmostEqual(reward.item(), -.002)

    def test_legacy_phase_two_still_requires_supported_rotation(self):
        task, world = self.make_task(simple=False)
        world.rotation_deg = 35
        for _ in range(11):
            _, reward, done = task.step(task.brake)
        self.assertFalse(done.item())
        self.assertEqual(reward.item(), 0)
        for phase in (1, 3):
            with self.assertRaisesRegex(ValueError, "only for pivot 2-2"):
                tasks.PivotTask(world, 1, "cpu", 60, "35", 11, phase, simple_turn_test=True)


if __name__ == "__main__":
    unittest.main()
