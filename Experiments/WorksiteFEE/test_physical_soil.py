import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from Experiments.IsaacPivot.soil_task_model import CELL_AREA
from Experiments.IsaacPivot.granular_bucket import from_bucket_local
from Experiments.IsaacPivot.test_move_task import FixedExpert
from Experiments.IsaacPivot.test_soil_task import SoilTestWorld
from Experiments.IsaacPivot.train import arguments, make_task
from .fee_model import load_settings, sample_mound_height
from .physical_soil import PhysicalSoil
from .preview_metrics import PreviewMetrics
from .tasks import FeeSoil


class BodyFixture:
    """Only the public indexed physics buffer contract; dynamics are tested separately in Isaac."""

    def __init__(self, count, slots):
        default = torch.zeros(count, slots, 13)
        default[:, :, 2], default[:, :, 3] = -4., 1.
        self.data = SimpleNamespace(default_object_state=default, object_link_pos_w=default[:, :, :3].clone(),
                                    object_com_lin_vel_w=default[:, :, 7:10].clone())

    def write_object_state_to_sim(self, values, env_ids=None, object_ids=None):
        slots = torch.arange(self.data.object_link_pos_w.shape[1]) if object_ids is None else torch.tensor(object_ids)
        self.data.object_link_pos_w[env_ids[:, None], slots] = values[:, :, :3]
        self.data.object_com_lin_vel_w[env_ids[:, None], slots] = values[:, :, 7:10]


class PhysicsLedgerTest(unittest.TestCase):
    def setUp(self):
        class Scene(dict):
            env_origins = torch.tensor([[0., 0., 0.], [36., 0., 0.]])
        self.bodies = BodyFixture(2, 20)
        self.world = SimpleNamespace(count=2, device="cpu", grain_radius=.10, scene=Scene(grains=self.bodies),
                                     yielded=torch.tensor([True, False]),
                                     fee_contact=SimpleNamespace(settings=dict(load_settings(), failure_angle_reference="surface")),
                                     snap={})
        self.soil = PhysicalSoil(self.world)
        self.cut = torch.tensor([[3.55, 0.], [3.55, 0.]])
        self.fill = torch.tensor([[0., 3.55], [0., 3.55]])
        self.reset(torch.arange(2))
        self.initial = self.soil.height.clone()
        self.quat = torch.tensor([[0., 0., 1., 0.]]).expand(2, -1)
        self.tip = torch.tensor([[3.42, 0., 1.],[3.42, 0., 1.]])

    def reset(self, ids):
        self.soil.reset(ids, self.cut[ids], self.fill[ids], self.cut[ids], 1.1, 1., 1., .6)

    def tick(self, dz=0.):
        prev = self.tip.clone()
        self.tip[:, 2] += dz
        self.world.snap["bucket_position"] = self.tip + torch.tensor([1.2300036, 0, 0])
        self.soil.step(prev, self.tip, torch.zeros(2), torch.ones(2, dtype=torch.bool), .02, bucket_quat=self.quat)

    def test_seeded_mound_changes_only_height_for_each_start_id(self):
        def task_with(settings):
            world = SimpleNamespace(**vars(self.world), settings=settings, material_seed=42, next_material_episode=100)
            return FeeSoil(world, 2, "cpu", 60, "unity", 42, stage="scoop", phase=2)

        settings = {"mound_height_m": [.7, 1.4]}
        legacy, configured = task_with({}), task_with(settings)
        for ids in (torch.tensor([0, 1]), torch.tensor([1]), torch.tensor([1, 0])):
            previous = configured.soil.height.clone()
            previous_volumes = configured.soil.initial_mound_volume_m3.clone()
            first = configured.world.next_material_episode
            layout = legacy._spawn_parameters(ids)
            actual = configured._spawn_parameters(ids)
            for original, current in zip(layout, actual):
                torch.testing.assert_close(original, current, atol=0, rtol=0)
            torch.testing.assert_close(legacy.fill, configured.fill, atol=0, rtol=0)
            torch.testing.assert_close(legacy.soil.height.clamp_max(0), configured.soil.height.clamp_max(0))
            heights = configured.soil.initial_mound_height_m[ids]
            expected = torch.tensor([sample_mound_height(settings, 42, first+i) for i in range(len(ids))])
            torch.testing.assert_close(heights, expected)
            self.assertTrue(((heights >= .7) & (heights <= 1.4)).all())
            base_h = legacy.soil.initial_mound_height_m[ids]
            base_fill = legacy.soil.height[ids].clamp_min(0)
            torch.testing.assert_close(configured.soil.height[ids].clamp_min(0), base_fill * (heights/base_h)[:, None, None])
            volume = configured.soil.height[ids].clamp_min(0).sum((1, 2)) * CELL_AREA
            torch.testing.assert_close(configured.soil.initial_mound_volume_m3[ids], volume)
            if len(ids) == 1:
                torch.testing.assert_close(configured.soil.height[0], previous[0])
                torch.testing.assert_close(configured.soil.initial_mound_volume_m3[0], previous_volumes[0])
            configured.world.next_material_episode += len(ids)
            legacy.world.next_material_episode += len(ids)
        first_heights = [sample_mound_height(settings, 42, i) for i in range(100,105)]
        self.assertEqual(len(set(first_heights)), 5)
        self.assertNotEqual(first_heights, [sample_mound_height(settings, 43, i) for i in range(100,105)])

    def test_scaled_zones_reach_the_observations_and_reset_real_terrain(self):
        def create(settings, phase):
            world = SoilTestWorld(2)
            world.scene, world.grain_radius, world.device = self.world.scene, .10, "cpu"
            world.settings, world.tail = settings, torch.zeros(2, 7)
            task = FeeSoil(world, 2, "cpu", 60, "unity", 42, stage="scoop", phase=phase)
            with patch.object(task.soil, "reset", wraps=task.soil.reset) as terrain:
                obs = task.reset(2)
                return task, obs, terrain.call_args.args

        legacy, _, old = create({}, 1)
        settings = {"zone_area_scale": 2., "pit_depth_scale": 2., "zone_min_gap_m": 1.}
        for phase in (1, 5):
            scaled, new_obs, new = create(settings, phase)
            self.assertAlmostEqual(scaled.soil.box_width**2 / legacy.soil.box_width**2, 2.)
            delta = (scaled.cut[:, :2] - scaled.fill[:, :2]).abs()
            self.assertTrue(((delta - scaled.soil.box_width).clamp_min(0.).norm(dim=1) >= 1.).all())
            for footprint in (scaled.cut, scaled.fill):
                reach = footprint[:, :2].norm(dim=1)
                self.assertTrue(((reach >= 3.1 - 1e-6) & (reach <= 4.2 + 1e-6)).all())
            self.assertEqual(new_obs.shape, (2, 165))
            torch.testing.assert_close(new_obs[:, 64:110:3] * .075, scaled.soil.cut_grid_m3)
            torch.testing.assert_close(new_obs[:, 112:158:3] * .075, scaled.soil.fill_grid_m3)
            spacing = (new_obs[:, 65:67] - new_obs[:, 62:64]).norm(dim=1) * 8
            torch.testing.assert_close(spacing, torch.full((2,), scaled.soil.box_width / 4))
            if phase == 1:
                for index, multiplier in ((4, 2.**.5), (5, 1.), (6, 2.**.5), (7, 2.)):
                    torch.testing.assert_close(new[index], old[index] * multiplier)

        baseline, _, _ = create(settings, 5)
        widened, _, shape = create(dict(settings, mound_radius_scale=1.25), 5)
        torch.testing.assert_close(widened.cut, baseline.cut, atol=0, rtol=0)
        torch.testing.assert_close(widened.soil.initial_mound_height_m, baseline.soil.initial_mound_height_m, atol=0, rtol=0)
        torch.testing.assert_close(widened.soil.height.clamp_max(0.), baseline.soil.height.clamp_max(0.), atol=0, rtol=0)
        self.assertTrue(((shape[3] - shape[1]).abs() + shape[4][:, None] <= widened.soil.box_width / 2 + 1e-6).all())
        gain = widened.soil.cut_grid_m3.sum(1) / baseline.soil.cut_grid_m3.sum(1)
        self.assertTrue(((gain > 1.30) & (gain < 1.58)).all(), gain)

        width = widened.soil.box_width
        fill = torch.tensor([[width + .65, width + .65], [width + .75, width + .75],
                             [width + 1.05, 0.]])
        self.assertEqual(widened._zones_too_close(torch.zeros_like(fill), fill).tolist(), [True, False, False])

    def test_recut_in_b_preserves_origin_and_debits_previous_delivery(self):
        s = self.soil
        lane = torch.tensor([0])
        # A deposited layer in B consists of 3 L of A soil and 1 L from elsewhere.
        ix = torch.argmin(s.positions.abs()).reshape(1)
        iy = torch.argmin((s.positions-self.fill[0, 1]).abs()).reshape(1)
        s._ledger(lane, ix, iy, torch.tensor([.004]), incoming_a=torch.tensor([.003]))
        recut = torch.tensor([.006])
        actual_source = s._ledger(lane, ix, iy, -recut, cut=recut)
        self.assertAlmostEqual(actual_source.item(), .003, places=7)
        self.assertAlmostEqual(s.net_fill_m3[0].item(), -.002, places=7)
        self.assertAlmostEqual(s.retained_a_in_b_m3[0].item(), 0., places=7)

    def make_dump_task(self, phase=1):
        world = SoilTestWorld(2)
        world.scene, world.grain_radius, world.device = self.world.scene, .10, "cpu"
        world.settings, world.tail = {}, torch.zeros(2, 7)
        task = FeeSoil(world, 2, "cpu", 1, "unity", 42, stage="dump", phase=phase, scoop_policy=FixedExpert(6))
        task.reset(2)
        return task

    def test_45_litre_handoff_requires_two_seconds_alongside_the_existing_lift(self):
        task = self.make_dump_task()
        task.seconds = 4.
        task.soil.payload_m3.fill_(.060)
        task.soil.payload_a_m3[:] = torch.tensor([.045, .0449])
        task.world.tip[:, 2] = task.s["tip_position"][:, 2] = 3.
        with patch.object(task.soil, "step"):
            task.step(task.brake)
            task.world.tip[:, 2] += .16
            for _ in range(9):
                task.step(task.brake)
            self.assertEqual(task.needs_scoop.tolist(), [True, True])
            task.step(task.brake)
            self.assertEqual(task.learning_mask.tolist(), [True, False])
            torch.testing.assert_close(task.start_dump_load_m3, torch.tensor([.045, 0.]))
            task.soil.retained_a_in_b_m3[0] = .03149
            self.assertFalse(task.step(task.brake)[2].any())
            task.soil.retained_a_in_b_m3[0] = .0315
            self.assertEqual(task.step(task.brake)[2].tolist(), [True, False])

    def test_combined_scoop_keeps_the_same_actions_and_clock_through_deposition(self):
        world = SoilTestWorld(2)
        world.scene, world.grain_radius, world.device = self.world.scene, .10, "cpu"
        world.settings, world.tail = {}, torch.zeros(2, 7)
        args = arguments(["--fee", "--step", "4A-6", "--device", "cpu", "--seconds", "4"])
        task = make_task(world, args)
        self.assertEqual(task.reset(2).shape, (2, 165))
        self.assertIsNone(task.scoop_policy)
        self.assertEqual(task.learning_mask.tolist(), [True, True])
        task.soil.payload_m3.fill_(.060)
        task.soil.payload_a_m3[:] = torch.tensor([.045, .0449])
        task.soil.retained_a_in_b_m3.fill_(.009)
        task.world.tip[:, 2] = task.s["tip_position"][:, 2] = 3.
        actions = torch.tensor([7, 8])
        with patch.object(task.soil, "step"):
            _, reward, done = task.step(actions)
            self.assertFalse(done.any())
            self.assertTrue((reward > 0.).all())
            self.assertEqual(world.last_action.tolist(), [7, 8])
            task.world.tip[:, 2] += .16
            for _ in range(9):
                task.step(actions)
            self.assertFalse(task.start_dump_load_m3.any())
            self.assertFalse(task.step(actions)[2].any())
            torch.testing.assert_close(task.start_dump_load_m3, torch.tensor([.045, 0.]))
            torch.testing.assert_close(task.time, torch.full((2,), 2.2))
            torch.testing.assert_close(task.target[0], task.fill[0])
            torch.testing.assert_close(task.target[1], task.cut[1])
            self.assertEqual(task.learning_mask.tolist(), [True, True])

            task.soil.retained_a_in_b_m3[0] = .009 + .03149
            self.assertFalse(task.step(actions.flip(0))[2].any())
            self.assertEqual(world.last_action.tolist(), [8, 7])
            task.soil.retained_a_in_b_m3[0] = .009 + .0315
            _, reward, done = task.step(actions)
            self.assertEqual(done.tolist(), [True, False])
            self.assertGreater(reward[0].item(), 1.)

    def test_loaded_approach_pays_for_new_ground_only_and_leaves_success_to_deposition(self):
        task = self.make_dump_task()
        task.fill.zero_()
        tip = task.s["tip_position"]
        tip[:] = torch.tensor([5.45, 0, 2.])  # 4 m from B's edge.
        task.soil.payload_a_m3.fill_(.060)
        task._start_dump(torch.arange(2))

        def advance(x, loads, expected):
            tip[:, 0] = torch.tensor(x)
            task.soil.payload_a_m3[:] = torch.tensor(loads)
            reward, success = task._dump_reward(task.learning_mask)
            torch.testing.assert_close(reward, torch.tensor(expected))
            self.assertFalse(success.any())
            self.assertFalse(task.phase_score.any())

        # A half-distance advance carrying half the initial A soil earns .075.
        # Lane 1 traverses the same distance empty, then reloads outside B.
        advance([3.45, 3.45], [.030, 0.], [.075, 0.])
        advance([5.45, 5.45], [.060, .060], [0., 0.])
        advance([3.45, 3.45], [.060, .060], [0., 0.])
        # Lane 0 now carries extra material; load weighting is capped at one.
        advance([1.45, 1.45], [.075, .060], [.15, .15])
        advance([0., 0.], [.030, .010], [0., 0.])
        torch.testing.assert_close(task.dump_approach_reward, torch.tensor([.225, .15]))
        torch.testing.assert_close(task.peak_dump_entry_load_m3, torch.tensor([.075, .060]))
        task.reset_lanes([1])
        torch.testing.assert_close(task.dump_approach_reward, torch.tensor([.225, 0.]))
        torch.testing.assert_close(task.peak_dump_entry_load_m3, torch.tensor([.075, 0.]))

    def test_dump_approach_ignores_scoop_and_handoff_inside_or_touching_the_footprint(self):
        task = self.make_dump_task()
        task.fill.zero_()
        tip = task.s["tip_position"]
        tip[:] = torch.tensor([0., 0., 3.])
        task.soil.payload_a_m3.fill_(.060)
        reward, _ = task._dump_reward(task.learning_mask)
        self.assertFalse(reward.any() or task.peak_dump_entry_load_m3.any())
        tip[1, 0] = 1.450005  # A few micrometres outside: no near-zero normalization.
        task._start_dump(torch.arange(2))
        torch.testing.assert_close(task.peak_dump_entry_load_m3, torch.tensor([.060, 0.]))
        with patch.object(task.soil, "step"):
            task.world.tip[:] = torch.tensor([0., 0., 5.])
            _, reward, _ = task.step(task.brake)
            self.assertFalse(reward.any() or task.dump_approach_reward.any())
            torch.testing.assert_close(task.peak_dump_entry_load_m3, torch.tensor([.060, .060]))

    def test_single_dump_step_rewards_net_delivery_and_one_terminal_bonus(self):
        with self.assertRaisesRegex(ValueError, "4B-1"):
            self.make_dump_task(phase=2)
        task = self.make_dump_task()
        # Both lanes have 60 L of A material in the bucket. A prior 9 L deposit in B is excluded.
        task.soil.payload_a_m3.fill_(.060)
        task.soil.retained_a_in_b_m3.fill_(.009)
        task._start_dump(torch.arange(2))
        with patch.object(task.soil, "step"):
            for net_delivery, expected_reward in ((.60, .60), (.40, -.20), (.69, .29)):
                task.soil.retained_a_in_b_m3[:] = .009 + .060 * net_delivery
                _, reward, done = task.step(task.brake)
                self.assertFalse(done.any())
                torch.testing.assert_close(reward, torch.full((2,), expected_reward))
                torch.testing.assert_close(task.phase_score, torch.full((2,), net_delivery / .70))
            task.soil.retained_a_in_b_m3[0] = .009 + .060 * .70
            _, reward, done = task.step(task.brake)
            self.assertEqual(done.tolist(), [True, False])
            torch.testing.assert_close(reward, torch.tensor([1.01, 0.]))
            _, reward, done = task.step(task.brake)
            self.assertEqual(done.tolist(), [False, True])
            self.assertEqual(task.success.tolist(), [True, False])
            self.assertFalse(reward.any())
            torch.testing.assert_close(task.reward_sum, torch.tensor([1.70, .69]))

    def test_blocked_soft_floor_one_bite_outside_a_and_no_harvesting_on_hold(self):
        world = self.world
        world.flat_cut_correction = True
        self.soil = PhysicalSoil(world)
        self.reset(torch.arange(2))
        start = self.soil.height.clone()
        self.tip[:] = torch.tensor([6., 0., .025])
        contact = world.fee_contact
        contact.floor_indent = torch.full((2,), .1)
        contact.actual_sweep = torch.zeros(2)
        contact.unresolved_sweep = torch.zeros(2)
        for _ in range(10):
            self.tick()
        self.assertEqual(self.soil.spawned_count.sum().item(), 0)
        contact.unresolved_sweep[:] = .015
        for _ in range(15):
            self.tick()
        count = self.soil.spawned_count.clone()
        self.assertEqual(count.tolist(), [1, 0])
        # Even moving already-emitted clods clear of the face doesn't reset
        # the budget. The other lane never reached its FEE threshold.
        self.bodies.data.object_link_pos_w[0, self.soil.live[0]] = torch.tensor([8., 0., 2.])
        for _ in range(32):
            self.tick()
        torch.testing.assert_close(self.soil.spawned_count, count)
        self.assertAlmostEqual((start-self.soil.height).sum().item()*CELL_AREA, self.soil.grain_volume, places=6)
        self.assertAlmostEqual(self.soil.net_cut_m3.sum().item(), 0., places=7)

    def test_horizontal_wedge_clips_to_the_real_top_of_each_cell(self):
        contact = self.world.fee_contact
        contact.settings = load_settings()
        contact.cut_direction_xy = torch.tensor([[1., 0.], [-1., 0.]])
        contact.failure_angle_deg = torch.full((2, 5), 45.)
        soil = PhysicalSoil(self.world)
        cells = torch.tensor([[.375, .375, .625], [-.375, -.375, -.625]])
        # At equal distance a bank is still above the plane after flat ground has run out.
        heights_above_toe = torch.tensor([[.20, .40, .40], [.20, .40, .40]])
        depth, coverage = soil._horizontal_wedge(heights_above_toe, cells, torch.zeros_like(cells), .70)
        torch.testing.assert_close(depth[:, 1] * coverage[:, 1], torch.full((2,), .045))
        torch.testing.assert_close(coverage[:, [0, 2]], torch.zeros(2, 2))

    def test_floor_credit_is_debited_by_geometric_cut_and_reset_by_deposition(self):
        self.world.flat_cut_correction = True
        self.soil = PhysicalSoil(self.world)
        self.reset(torch.arange(2))
        location = tuple(torch.tensor([i]) for i in (0, 87, 64))
        self.soil._failed_floor[location] = .002
        self.soil._ledger(*location, torch.tensor([-.0005]), cut=torch.tensor([.0005]))
        self.assertAlmostEqual(self.soil._failed_floor[location].item(), .0015, places=7)
        self.soil._ledger(*location, torch.tensor([.001]), incoming_a=torch.tensor([0.]))
        self.assertEqual(self.soil._failed_floor[location].item(), 0.)

    def test_preview_a_gross_cut_and_b_net_fill_weight_their_own_zone_overlap(self):
        stats = self.world.preview_metrics = PreviewMetrics(2, "cpu")
        soil = self.soil
        lane = torch.tensor([0])
        def cell(x, y):
            return lane, (soil.positions-x).abs().argmin().reshape(1), (soil.positions-y).abs().argmin().reshape(1)
        volume = torch.tensor([.01])
        # Outside and inside ledger removals both create grains. Count only the part removed in A.
        soil._ledger(*cell(-5., -5.), -volume, cut=volume)
        soil._ledger(*cell(3.55, 0.), -volume, cut=volume)
        soil._ledger(*cell(3.55, 0.), volume, incoming_a=torch.zeros_like(volume))
        soil._ledger(*cell(3.55, 0.), -.4*volume, cut=.4*volume)
        # A's lower x edge is at 2.10. Cell [2.00, 2.25] overlaps by 60%.
        soil._ledger(*cell(2.125, 0.), -volume, cut=volume)
        # B has the same lower y edge. Credit all deposited origins and debit removal.
        soil._ledger(*cell(0., 3.55), volume, incoming_a=torch.zeros_like(volume))
        soil._ledger(*cell(0., 3.55), -.3*volume, cut=.3*volume)
        soil._ledger(*cell(0., 2.125), volume, incoming_a=volume*.2)
        task = SimpleNamespace(soil=soil, reward_sum=torch.zeros(2))
        stats.finish(lane, task)
        self.assertAlmostEqual(stats.summary()["mean_cut_a_l"], 20., places=4)
        self.assertAlmostEqual(stats.summary()["mean_fill_b_l"], 13., places=4)

    def test_only_supported_resting_loose_clods_merge_on_a_mound(self):
        self.world.flat_cut_correction = True
        s = PhysicalSoil(self.world)
        self.soil = s
        self.reset(torch.arange(2))
        s.height[:] = .5
        inside = torch.zeros_like(s.live)
        active = torch.ones(2, dtype=torch.bool)
        s.live[0, :4] = True
        xyz = self.bodies.data.object_link_pos_w.clone() - s.origins[:, None]
        xyz[0, :4] = torch.tensor([[0., 0., .6], [1., 0., .3], [2., 0., .8], [3., 0., .6]])
        inside[0, 3] = True
        for _ in range(26):
            s._settle(xyz, inside, active, .02)
        self.assertEqual(s.live[0, :4].tolist(), [False, True, True, True])
        self.assertAlmostEqual(s._deposited.sum().item(), s.grain_volume, places=6)

    def test_geometric_mound_stroke_is_identical_without_native_floor_contact(self):
        self.world.fee_contact.floor_indent = torch.zeros(2)
        self.world.fee_contact.actual_sweep = torch.zeros(2)
        self.world.fee_contact.unresolved_sweep = torch.zeros(2)
        start_tip = self.tip.clone()
        runs = []
        for enabled in (False, True):
            self.world.flat_cut_correction = enabled
            self.soil = PhysicalSoil(self.world)
            self.reset(torch.arange(2))
            self.tip = start_tip.clone()
            for _ in range(32):
                self.tick(-.015)
            runs.append((self.soil.spawned_count.clone(), self.soil.height.clone(), self.soil.payload_m3.clone()))
        self.assertGreater(runs[0][0][0], 0)
        for old, new in zip(*runs):
            torch.testing.assert_close(old, new, rtol=0, atol=0)

    def test_lane_failure_pool_hold_and_measured_pickup(self):
        for _ in range(32):
            self.tick(-.015)
        s = self.soil
        n = s.live[0].sum().item()
        self.assertGreater(n, 0)
        self.assertEqual(s.live[1].sum(), 0)
        self.assertTrue(torch.equal(self.initial[1], s.height[1]))
        self.assertAlmostEqual(n*s.grain_volume, (self.initial[0] - s.height[0]).sum().item()*CELL_AREA, places=6)
        self.assertAlmostEqual(n*s.grain_volume, s.net_cut_m3[0].item(), places=6)
        # Actual body centres determine payload, including a clod held in an airborne bucket.
        self.world.yielded[:] = False
        self.tip[:, 2] = 3.
        pos = self.tip[0] + torch.tensor([1.2300036, 0., 0.])
        inside = from_bucket_local(torch.tensor([.5, 0., .5]), pos, self.quat[0])
        self.bodies.data.object_link_pos_w[0, s.live[0]] = inside
        self.tick()
        self.assertAlmostEqual(s.payload_m3[0].item(), n*s.grain_volume, places=6)
        self.assertAlmostEqual(s.payload_a_m3[0].item(), n*s.grain_volume, places=6)
        # Resetting another environment must leave this one and its live clods intact.
        before = self.bodies.data.object_link_pos_w[0].clone()
        self.reset(torch.tensor([1]))
        torch.testing.assert_close(self.bodies.data.object_link_pos_w[0], before)
        self.bodies.data.object_link_pos_w[0, s.live[0]] = torch.tensor([0., 3.55, .1])
        for _ in range(12):
            self.tick()
        self.assertEqual(s.payload_m3[0], 0.)
        self.assertEqual(s.net_fill_m3[0], 0.)
        for _ in range(15):
            self.tick()
        self.assertAlmostEqual(s.retained_a_in_b_m3[0].item(), n*s.grain_volume, places=6)
        self.assertAlmostEqual(s.net_fill_m3[0].item(), n*s.grain_volume, places=6)
        self.assertAlmostEqual((s.height[0]-self.initial[0]).sum().item()*CELL_AREA, 0, places=6)
        self.assertEqual(s.live.sum(), 0)
        torch.testing.assert_close(s.cut_grid_m3, s._initial_remaining(s.height.clamp_min(0.), self.cut))
        torch.testing.assert_close(s.fill_grid_m3, s._initial_remaining((-s.height).clamp_min(0.), self.fill))


if __name__ == "__main__":
    unittest.main()
