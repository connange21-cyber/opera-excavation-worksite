import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from .preview_metrics import PreviewMetrics, blade_touches


class PreviewMetricsTest(unittest.TestCase):
    def test_blade_physx_contact_geometry_includes_unloaded_touch_only_at_actual_contact(self):
        view = Mock()
        separation = torch.tensor([[.005], [0.], [-.002], [.004], [.006], [-7.]])
        loads = torch.tensor([[0.], [0.], [0.], [2.], [0.], [0.]])
        counts = torch.tensor([[1, 1], [1, 0], [1, 0], [1, 0], [0, 0]], dtype=torch.int32)
        starts = torch.tensor([[0, 1], [2, -1], [3, -1], [4, -1], [-1, -1]], dtype=torch.int32)
        view.get_contact_data.return_value = (loads, None, None, separation, counts, starts)
        # Exact touch, penetration, loaded speculative pair, separated pair, no contacts.
        self.assertEqual(blade_touches(view, .02).tolist(), [True, True, True, False, False])
        view.get_contact_data.assert_called_once_with(.02)

    def test_different_episode_lengths_contact_sources_and_partial_reset(self):
        metrics = PreviewMetrics(2, "cpu")
        active = torch.tensor([True, True])
        zero = torch.zeros((2, 3))
        reading = dict(blade_measured_force_w=torch.tensor([[3., 4., 0.], [-12., 0., 0.]]),
                       blade_ground_force_w=torch.tensor([[0., 1., 0.], [0., 0., 0.]]))
        no = torch.zeros_like(active)
        metrics.sample_blade(active, reading, active, active, .25)
        metrics.record_cut_a(torch.tensor([0, 1]), torch.tensor([.020, .060]))
        task = SimpleNamespace(reward_sum=torch.tensor([-3., 5.]), soil=SimpleNamespace(net_fill_m3=torch.tensor([-.002, .010])))
        metrics.finish(torch.tensor([0]), task)
        self.assertEqual(metrics.summary()["mean_blade_reaction_n"], 5.)
        self.assertEqual(metrics.summary()["mean_episode_reward"], -3.)
        metrics.reset_lanes(torch.tensor([0]))
        # A parked lane and the contact-free interval make no contribution even with F/T residual.
        reading["blade_ground_force_w"] = zero
        metrics.sample_blade(torch.tensor([False, True]), reading, no, active, .75)
        # Independent blade/grain contact. A little rear-only support is immaterial.
        reading["blade_measured_force_w"][1] = torch.tensor([0., 0., 3.])
        reading["bucket_ground_vertical_n"] = torch.tensor([500., 500.])
        metrics.sample_blade(torch.tensor([False, True]), reading, active, no, .5)
        metrics.finish(torch.tensor([1]), task)
        result = metrics.summary()
        self.assertEqual(result["blade_contact_seconds"], 1.)
        self.assertAlmostEqual(result["mean_blade_reaction_n"], (5*.25 + 12*.25 + 3*.5)/1.)
        self.assertEqual(result["mean_episode_reward"], 1.)
        self.assertAlmostEqual(result["mean_cut_a_l"], 40., places=4)
        self.assertAlmostEqual(result["mean_fill_b_l"], 4., places=4)

    def test_no_soil_contact_and_concurrent_bare_roadbed_load(self):
        metrics = PreviewMetrics(1, "cpu")
        yes, no = torch.tensor([True]), torch.tensor([False])
        task = SimpleNamespace(reward_sum=torch.zeros(1))
        reading = dict(blade_measured_force_w=torch.tensor([[3., 0., 104.]]),
                       blade_ground_force_w=torch.tensor([[0., 0., 100.]]))
        # Bare slab in an excavated hollow. Its load and contact time must both be absent.
        metrics.sample_blade(yes, reading, no, no, .1)
        metrics.finish(torch.tensor([0]), task)
        self.assertIsNone(metrics.summary()["mean_blade_reaction_n"])
        self.assertEqual(metrics.summary()["blade_contact_seconds"], 0.)
        metrics.reset_lanes(torch.tensor([0]))
        # A soil clod now touches the blade at the same time. Subtract the slab component.
        metrics.sample_blade(yes, reading, yes, no, .1)
        # A zero load while the blade is still in modeled soil belongs in the denominator.
        reading["blade_measured_force_w"].zero_()
        reading["blade_ground_force_w"].zero_()
        metrics.sample_blade(yes, reading, yes, yes, .1)
        metrics.finish(torch.tensor([0]), task)
        self.assertAlmostEqual(metrics.summary()["mean_blade_reaction_n"], 2.5)
        self.assertAlmostEqual(metrics.summary()["blade_contact_seconds"], .2)

    def test_inflight_values_and_parked_lane_before_first_finish(self):
        metrics = PreviewMetrics(1, "cpu")
        panel = Mock()
        task = SimpleNamespace(active=torch.tensor([True]), reward_sum=torch.tensor([-.5]),
                               soil=SimpleNamespace(net_fill_m3=torch.tensor([-.002])))
        done = torch.tensor([False])
        force = torch.tensor([[0., 0., 25.]])
        reading = dict(blade_measured_force_w=force, blade_ground_force_w=force)
        metrics.sample_blade(task.active, reading, task.active, task.active, .02)
        metrics.record_cut_a(torch.tensor([0]), torch.tensor([.01]))
        metrics.update_panel(panel, 3, task, done)
        shown = panel.update_preview.call_args.kwargs
        self.assertIsNone(shown["mean_reward"])
        self.assertIsNone(shown["mean_blade_n"])
        self.assertIsNone(shown["mean_cut_a_l"])
        self.assertIsNone(shown["mean_fill_b_l"])
        self.assertAlmostEqual(shown["current_blade_n"], 25., places=5)
        self.assertAlmostEqual(shown["current_cut_a_l"], 10., places=5)
        self.assertAlmostEqual(shown["current_fill_b_l"], -2., places=5)
        self.assertEqual(shown["current_reward"], -.5)
        task.active[:] = False
        metrics.update_panel(panel, 3, task, done)
        self.assertIsNone(panel.update_preview.call_args.kwargs["current_reward"])
