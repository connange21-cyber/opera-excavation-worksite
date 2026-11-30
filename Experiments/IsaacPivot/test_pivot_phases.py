"""Exercise pivot phase boundaries and Unity reward variants with controlled contacts."""

import unittest

import torch

from .observations import heading
from .task import PivotTask
from .test_continuous_training import FlatTestWorld


class PivotFixture(FlatTestWorld):
    def __init__(self):
        super().__init__(1)
        self.rear = False
        self.teeth = False
        self.rotation_deg = 0.0

    def snapshot(self):
        s = super().snapshot()
        s["base_position"] = torch.zeros(1, 3)
        yaw = heading(self.pose) + torch.deg2rad(torch.tensor(self.rotation_deg))
        quat = self.pose.clone()
        quat[:, 0] = (yaw / 2).cos()
        quat[:, 3] = -(yaw / 2).sin()
        s["base_quat"] = quat
        s["rear_grounded"] = torch.tensor([self.rear])
        s["teeth_grounded"] = torch.tensor([self.teeth])
        s["bucket_grounded"] = torch.tensor([self.rear or self.teeth])
        s["rear_supported"] = torch.tensor([self.rear and not self.teeth])
        return s


class PivotPhaseTest(unittest.TestCase):
    def make_task(self, phase, goal="unity"):
        world = PivotFixture()
        task = PivotTask(world, 1, "cpu", 60, goal, 11, phase=phase)
        task.reset(1)
        return task, world

    def test_rear_contact_requires_clear_teeth(self):
        task, world = self.make_task(1)
        world.rear = world.teeth = True
        _, reward, done = task.step(task.brake)
        self.assertFalse(done.item())
        self.assertEqual(reward.item(), 0)
        world.teeth = False
        _, reward, done = task.step(task.brake)
        self.assertTrue(done.item() and task.success.item())
        self.assertEqual(reward.item(), 1)

    def test_turn_reward_modes(self):
        for goal in ("unity", "medium"):
            with self.subTest(goal=goal):
                task, world = self.make_task(2, goal)
                world.rear = True
                _, first, _ = task.step(task.brake)
                world.rotation_deg = task.initial.item()
                _, reward, done = task.step(task.brake)
                self.assertTrue(done.item() and task.success.item())
                self.assertAlmostEqual(first.item(), 1 if goal == "unity" else .05, places=5)
                expected = 1 if goal == "unity" else 1 + .05 * abs(task.initial.item())
                self.assertAlmostEqual(reward.item(), expected, places=4)

    def test_landing_requires_half_a_second_after_releasing_bucket(self):
        task, world = self.make_task(3, "35")
        world.rear = True
        _, first, _ = task.step(task.brake)
        self.assertEqual(first.item(), 0)
        world.rotation_deg = task.initial.item()
        _, gain, done = task.step(task.brake)
        self.assertAlmostEqual(gain.item(), 1, places=4)
        self.assertFalse(done.item())
        world.rear = False
        for elapsed in (.2, .4):
            obs, _, done = task.step(task.brake)
            self.assertFalse(done.item())
            self.assertAlmostEqual(obs[0, 22].item(), elapsed / .5, places=5)
        obs, gain, done = task.step(task.brake)
        self.assertTrue(done.item() and task.success.item())
        self.assertAlmostEqual(gain.item(), 1, places=5)
        self.assertAlmostEqual(obs[0, 22].item(), 1, places=5)


if __name__ == "__main__":
    unittest.main()
