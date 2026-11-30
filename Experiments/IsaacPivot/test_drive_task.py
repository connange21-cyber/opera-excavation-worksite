"""Regression tests for Unity drive task distances, parking, and navigation observations."""

import math
import unittest

import torch

from .drive_task import DriveTask, footprint_distance
from .test_continuous_training import FlatTestWorld


class NavigationWorld(FlatTestWorld):
    def __init__(self, count):
        super().__init__(count)
        self.position = torch.zeros(count, 3)
        self.applied_drive = torch.zeros(count)

    def snapshot(self):
        state = super().snapshot()
        state.update(base_position=self.position.clone(), tip_position=self.position.clone(),
                     drive=self.applied_drive.clone())
        return state


class SettlingNavigationWorld(NavigationWorld):
    """Small chassis translation and yaw change between spawn and the first decision."""

    def snapshot(self):
        state = super().snapshot()
        settled = self.ages >= 30
        state["base_position"][settled, :2] += torch.tensor([.06, -.04])
        state["tip_position"] = state["base_position"].clone()
        rotation = self.pose.clone()
        half_yaw = torch.atan2(rotation[settled, 3], rotation[settled, 0]) + math.radians(1.) / 2
        rotation[settled, 0] = half_yaw.cos()
        rotation[settled, 3] = half_yaw.sin()
        state["base_quat"] = rotation
        return state


class DriveTaskTest(unittest.TestCase):
    def scenario(self, phase, *, move=False):
        world = NavigationWorld(2)
        task = DriveTask(world, 2, "cpu", 5, "native", 42, phase, move=move)
        observation = task.reset(2)
        self.assertEqual(observation.shape, (2, 158))
        return task, world

    def test_approach_rewards_both_chassis_and_tip_distance_to_box(self):
        task, world = self.scenario(1)
        goal_angle = task.initial.abs()
        self.assertTrue(torch.all((goal_angle < .01) | (goal_angle > 179.99)))
        self.assertTrue(torch.allclose(world.joints[0], torch.tensor([-46.,114.,46.,0.]).deg2rad()))
        world.position[:] = task.cut
        world.position[:, 0] += 1.75  # Within 0.4 m of the nearest side, not the center.
        self.assertTrue(torch.allclose(footprint_distance(world.position, task.cut), torch.full((2,), .3)))
        _, reward, done = task.step(task.brake)
        self.assertTrue(done.all())
        self.assertTrue(task.success.all())
        expected = 1.25 * (task.initial_distance - .3) / task.initial_distance
        self.assertTrue(torch.allclose(reward, expected))

    def test_parking_destination_is_on_settled_track_axis_across_seeds_and_lane_resets(self):
        for seed in (7, 42, 318, 571):
            with self.subTest(seed=seed):
                task = DriveTask(SettlingNavigationWorld(32), 32, "cpu", 5, "native", seed, phase=2)
                observation = task.reset(32)
                for batch in range(2):
                    # Both the observation used for driving and the actual scoring square agree.
                    torch.testing.assert_close(task.target, task.cut)
                    self.assertLess(observation[:, 1].abs().max().item() * 4, 1e-4)
                    forward_distance = observation[:, 0] * 4
                    self.assertTrue((forward_distance > 0).any() and (forward_distance < 0).any())
                    self.assertTrue(torch.all((forward_distance.abs() >= 5 - 1e-4)
                                              & (forward_distance.abs() <= 8 + 1e-4)))
                    if batch == 0:
                        fixed_targets = task.cut[1::2].clone()
                        task.reset_lanes(torch.arange(0, 32, 2))
                        for _ in range(3):
                            observation, _, _ = task.step(task.brake)
                        torch.testing.assert_close(task.cut[1::2], fixed_targets)

    def test_move_manager_keeps_targets_requiring_a_turn(self):
        task = DriveTask(NavigationWorld(64), 64, "cpu", 5, "native", 42, phase=1, move=True)
        observation = task.reset(64)
        lateral_metres = observation[:, 1].abs() * 4
        self.assertTrue((lateral_metres > 2).any())
        self.assertTrue((lateral_metres < 1e-4).any())

    def test_park_requires_half_a_second_after_drive_released(self):
        task, world = self.scenario(2)
        world.position[:] = task.cut
        world.applied_drive.fill_(1)
        task.step(task.brake)
        world.applied_drive.zero_()
        for _ in range(2):
            self.assertFalse(task.step(task.brake)[2].any())
        _, reward, done = task.step(task.brake)
        self.assertTrue(done.all())
        self.assertTrue(torch.equal(reward, torch.ones_like(reward)))
        self.assertTrue(torch.allclose(task.time, torch.full((2,), .7)))

    def test_manager_reference_preserves_time_and_selected_plant_state(self):
        task, world = self.scenario(1, move=True)
        task.step(task.brake)
        world.position[:] = task.cut
        _, reward, _ = task.step(task.brake)
        self.assertTrue(torch.all(reward == 0))  # The manager gets no approach shaping.
        before = task.observation().clone()
        after = task.begin_pivot_option(torch.tensor([0]))
        self.assertTrue(torch.equal(before[1], after[1]))
        self.assertEqual(float(after[0, 20]), 0)
        self.assertEqual(float(after[0, 59]), float(before[0, 59]))
        for _ in range(2):
            _, reward, done = task.step(task.brake)
        self.assertTrue(done.all())
        self.assertTrue(torch.equal(reward, torch.ones_like(reward)))


if __name__ == "__main__":
    unittest.main()
