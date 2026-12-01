"""Exercise all stage-4 reward and handoff contracts independently of PhysX."""
import unittest
from unittest.mock import patch

import torch

from .soil_task import SoilTask
from .test_continuous_training import FlatTestWorld
from .test_move_task import FixedExpert


class SoilTestWorld(FlatTestWorld):
    def __init__(self, count):
        super().__init__(count)
        self.tip = torch.zeros((count, 3))
        self.tip[:, 0], self.tip[:, 2] = 3.7, 1.5
        self.tip_velocity = torch.zeros_like(self.tip)
        self.bucket_quat = torch.zeros_like(self.pose)
        self.bucket_quat[:, 2] = 1  # Mouth faces up.
        self.last_action = None

    def snapshot(self):
        state = super().snapshot()
        state.update(base_position=torch.zeros_like(self.tip), tip_position=self.tip.clone(),
                     swing_position=torch.zeros_like(self.tip), bucket_quat=self.bucket_quat.clone(),
                     bucket_grounded=torch.zeros(self.count))
        return state

    def step(self, actions, duration):
        self.last_action = actions.clone()
        self.tip += self.tip_velocity * duration
        return super().step(actions, duration)


class SoilTaskTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def create(self, stage, phase, count=1, seconds=3):
        world = SoilTestWorld(count)
        expert = FixedExpert(6) if stage == "dump" else None
        task = SoilTask(world, count, "cpu", seconds, "unity", 42,
                        stage=stage, phase=phase, scoop_policy=expert)
        obs = task.reset(count)
        self.assertTrue(torch.isfinite(obs).all())
        self.assertEqual(obs.shape, (count, 158))
        return task, world

    def test_layout_policy_observations_and_independent_resets(self):
        for phase in (1, 4):
            task, world = self.create("scoop", phase, count=10)
            obs = task.observation()
            distances = task.cut[:, :2].norm(dim=1)
            self.assertTrue((distances >= 3.1 - 1e-5).all() and (distances <= 4.2 + 1e-5).all())
            self.assertTrue(((task.cut[:, :2] - task.fill[:, :2]).abs().amax(dim=1) >= 3.025).all())
            self.assertTrue(torch.all(obs[:, 60:62] > 0))
            torch.testing.assert_close(obs[:, 64:110:3] * .075, task.soil.cut_grid_m3)
            torch.testing.assert_close(obs[:, 112:158:3] * .075, task.soil.fill_grid_m3)
            self.assertTrue((obs[:, 112:158:3].sum(1) > 0).all())
            self.assertFalse(torch.allclose(obs[:, 50:53], obs[:, 53:56]))
            if phase == 1:
                self.assertTrue(((task.initial.abs() >= 32-1e-4) & (task.initial.abs() <= 65+1e-4)).all())
            kept = task.soil.height[1:].clone()
            targets = task.fill[1:].clone()
            task.reset_lanes([0])
            for _ in range(3):
                task.step(task.brake)
            torch.testing.assert_close(kept, task.soil.height[1:])
            torch.testing.assert_close(targets, task.fill[1:])
            self.assertTrue(task.active[0])

    def test_first_swing_holds_for_half_second_and_early_loading_fails(self):
        task, world = self.create("scoop", 1, count=2)
        world.tip[:, :2] = task.cut[:, :2]
        task.soil.payload_m3[1] = .003
        with patch.object(task.soil, "step"):
            for _ in range(2):
                task.step(task.brake)
            self.assertFalse(task.success.any())
            self.assertEqual(task.end_names[int(task.end_codes[1])], "loaded_before_alignment")
            _, _, done = task.step(task.brake)
            self.assertTrue(done[0] and task.success[0])
            self.assertAlmostEqual(float(task.time[0]), .5, places=5)
            self.assertGreaterEqual(float(task.reward_sum[0]), 1.)

    def test_cut_and_source_load_goals_count_different_measurements(self):
        for phase, metric, name in ((2, "net_cut_m3", "cut_target"), (3, "payload_a_m3", "load_target")):
            task, _ = self.create("scoop", phase)
            task.soil.payload_m3[:] = .075  # A full load from elsewhere cannot complete either target.
            with patch.object(task.soil, "step"):
                _, reward, done = task.step(task.brake)
                self.assertFalse(done.item())
                self.assertEqual(reward.item(), 0.)
                getattr(task.soil, metric).fill_(.075)
                _, reward, done = task.step(task.brake)
                self.assertTrue(done.item() and task.success.item())
                self.assertEqual(task.end_names[task.end_codes.item()], name)
                self.assertAlmostEqual(reward.item(), .25 if phase == 2 else 1.)

    def test_lift_tracks_height_only_while_sufficient_a_soil_is_in_bucket(self):
        task, world = self.create("scoop", 4)
        with patch.object(task.soil, "step"):
            task.soil.payload_m3[:], task.soil.payload_a_m3[:] = .075, .05
            task.step(task.brake)
            world.tip[:, 2] += .3
            self.assertFalse(task.step(task.brake)[2].item())
            task.soil.payload_a_m3.fill_(.06)
            task.step(task.brake)
            world.tip[:, 2] += .16
            _, _, done = task.step(task.brake)
            self.assertTrue(done.item() and task.success.item())

    def test_hold_pays_only_improvements_to_the_two_second_minimum(self):
        task, _ = self.create("scoop", 5)
        def tick():
            reward, success = task._scoop_reward(task.active)
            return reward.item(), success.item()

        task.soil.payload_m3.fill_(.075)  # Includes 45 L from outside A.
        task.soil.payload_a_m3.fill_(.030)
        tick()
        task.s["tip_position"][:, 2] += .16
        for _ in range(99):
            self.assertEqual(tick(), (0., False))
        reward, success = tick()
        self.assertAlmostEqual(reward, .4, places=6)
        self.assertFalse(success)
        self.assertEqual(task.hold.item(), 0.)  # Legacy loaded-lift observation still requires 60 L.
        self.assertEqual(tick(), (0., False))

        # A momentary spill to 15 L remains the bottleneck until it ages out.
        task.soil.payload_a_m3.fill_(.015)
        tick()
        task.soil.payload_a_m3.fill_(.045)
        tick()  # Instantaneous load shaping is separate.
        for _ in range(98):
            self.assertEqual(tick(), (0., False))
        reward, success = tick()
        self.assertAlmostEqual(reward, .2, places=6)
        self.assertFalse(success)

    def test_hold_threshold_interruption_and_lane_reset(self):
        task, _ = self.create("scoop", 5, count=2)
        task.soil.payload_m3.fill_(.075)
        task.soil.payload_a_m3[:] = torch.tensor([.060, .059])
        task._scoop_reward(task.active)
        task.s["tip_position"][:, 2] += .16
        for _ in range(99):
            _, success = task._scoop_reward(task.active)
            self.assertFalse(success.any())
        task.s["bucket_grounded"][0] = 1
        _, success = task._scoop_reward(task.active)
        self.assertFalse(success.any())
        torch.testing.assert_close(task.best_retained_load, torch.tensor([0., 59 / 75]))
        task.reset_lanes([1])
        self.assertEqual(task.best_retained_load.tolist(), [0., 0.])
        self.assertFalse(task.retained_load_window[:, 1].any())
        task.s["tip_position"][0, 2] += .16  # reset_lanes refreshed the world's snapshot.
        for _ in range(99):
            _, success = task._scoop_reward(task.active)
            self.assertFalse(success.any())
        reward, success = task._scoop_reward(task.active)
        self.assertEqual(success.tolist(), [True, False])
        self.assertAlmostEqual(reward[0].item(), .8, places=6)
        self.assertAlmostEqual(task.hold[0].item(), 2., places=5)

    def test_clearance_and_partial_lane_resets_preserve_other_lane_history(self):
        task, world = self.create("scoop", 5, count=2)
        task.soil.payload_m3.fill_(.075)
        task.soil.payload_a_m3.fill_(.075)
        task._scoop_reward(task.active)
        world.tip[:, 2] += .16
        task.s = world.snapshot()
        # The tip was lifted far enough, but is initially only 7 cm above the local surface.
        with patch.object(task.soil, "surface_height", return_value=world.tip[:, 2] - .07):
            for _ in range(100):
                task._scoop_reward(task.active)
        self.assertFalse(task.retained_load_window.any())
        for _ in range(99):
            _, success = task._scoop_reward(task.active)
            self.assertFalse(success.any())
        task.reset_lanes([1])  # The other lane has only one tick left.
        reward, success = task._scoop_reward(task.active)
        self.assertEqual(success.tolist(), [True, False])
        self.assertAlmostEqual(reward[0].item(), 1., places=6)
        self.assertFalse(task.retained_load_window[:, 1].any())

    def test_handoff_only_after_frozen_scoop_and_delivered_volume_after_handoff(self):
        for phase in (1, 2):
            task, world = self.create("dump", phase, count=2, seconds=3)
            action = torch.tensor([9, 18])
            with patch.object(task.soil, "step"):
                task.soil.payload_m3[0], task.soil.payload_a_m3[0] = .075, .06
                task.soil.retained_a_in_b_m3[0] = .01  # already at B before handing off
                task.step(action)
                torch.testing.assert_close(world.last_action, torch.tensor([6, 6]))
                self.assertFalse(task.learning_mask.any())
                world.tip[0, 2] += .16
                for _ in range(9):
                    _, reward, done = task.step(action)
                    self.assertFalse(reward.any() or done.any())
                    self.assertFalse(task.learning_mask.any())
                _, reward, done = task.step(action)
                self.assertFalse(reward.any() or done.any())
                self.assertEqual(task.learning_mask.tolist(), [True, False])
                self.assertEqual(task.time[0], 0.)
                self.assertAlmostEqual(task.start_dump_load_m3[0].item(), .06, places=6)
                torch.testing.assert_close(task.target[0], task.fill[0])
                self.assertEqual(len(world.resets), 1)
                task.soil.retained_a_in_b_m3[0] += .02
                _, reward, done = task.step(action)
                torch.testing.assert_close(world.last_action, torch.tensor([9, 6]))
                self.assertFalse(done.any())
                self.assertAlmostEqual(float(reward[0]), 1/3, places=5)
                task.soil.retained_a_in_b_m3[0] += .022
                _, _, done = task.step(action)
                self.assertTrue(done[0] and task.success[0])
                self.assertAlmostEqual(float(task.reward_sum[0]), .7 + (phase == 2), places=5)
                for _ in range(7):
                    task.step(action)
                self.assertEqual(task.end_names[int(task.end_codes[1])], "setup_timeout")
                self.assertEqual(float(task.reward_sum[1]), 0.)

    def test_real_soil_flows_from_cut_to_loaded_handoff_to_credited_B(self):
        # Prescribe measured lip poses to the test articulation. All soil quantities
        # and all reward decisions come from the production soil model and task.
        task, world = self.create("dump", 2, seconds=15)
        soil = task.soil
        size = len(soil.positions)
        ix, iy = divmod(int(soil.height[0].argmax()), size)
        crest = soil.height[0, ix, iy].item()
        world.tip[0] = torch.tensor([soil.positions[ix], soil.positions[iy], crest + .12])
        task.step(task.brake)
        world.tip_velocity[0, 2] = -.5
        for _ in range(10):
            task.step(task.brake)
            if soil.payload_a_m3.item() >= .06:
                break
        self.assertGreaterEqual(soil.payload_a_m3.item(), .06)
        self.assertTrue(task.needs_scoop[0])
        world.tip_velocity[0, 2] = 1.
        for _ in range(20):
            task.step(task.brake)
            if not task.needs_scoop[0]:
                break
        world.tip_velocity.zero_()
        self.assertTrue(task.learning_mask[0])
        self.assertEqual(len(world.resets), 1)
        self.assertEqual(task.reward_sum.item(), 0.)
        # Move above B with a closed bucket before releasing the retained source load.
        world.tip_velocity[0, :2] = (task.fill[0, :2] - world.tip[0, :2]) / 2.
        for _ in range(10):
            task.step(task.brake)
        self.assertEqual(soil.retained_a_in_b_m3.item(), 0.)
        world.tip_velocity.zero_()
        world.bucket_quat[0] = torch.tensor([1., 0., 0., 0.])
        for _ in range(4):
            task.step(task.brake)
            if not task.active[0]:
                break
        self.assertTrue(task.success[0])
        self.assertGreaterEqual(soil.retained_a_in_b_m3.item(), .7 * task.start_dump_load_m3.item() - 1e-6)
        self.assertGreaterEqual(task.reward_sum.item(), 1.7 - 1e-5)


if __name__ == "__main__":
    unittest.main()
