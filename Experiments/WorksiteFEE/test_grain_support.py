import math
import unittest

import torch

from Experiments.IsaacPivot.soil_task_model import CELL_SIZE_M, GRID_SIZE, LOW_XY_M
from .grain_support import contact_wrench, surface_contact


class GrainSupportTest(unittest.TestCase):
    def test_slope_normal_gap_and_disabled_lanes(self):
        positions = LOW_XY_M + (torch.arange(GRID_SIZE) + .5) * CELL_SIZE_M
        height = .6 + .4 * positions[:, None] + .2 * positions[None, :]
        inv_norm = 1 / math.sqrt(1 + .4**2 + .2**2)
        centre_z = .6 + (.1 - .003) / inv_norm
        xyz = torch.tensor([[[0., 0., centre_z]]]).expand(3, -1, -1)
        heights = torch.stack((height, torch.zeros_like(height), -torch.ones_like(height)))
        normal, gap, raised = surface_contact(heights, xyz, .1)
        torch.testing.assert_close(normal[0, 0], torch.tensor([-.4, -.2, 1.]) * inv_norm)
        self.assertAlmostEqual(gap[0, 0].item(), -.003, places=6)
        self.assertEqual(raised[:, 0].tolist(), [True, False, False])
        force, _ = contact_wrench(normal, gap, raised, torch.zeros_like(xyz), torch.zeros_like(xyz),
                                  .1, 2., .02, 9.81)
        self.assertGreater(force[0, 0, 2], 0.)
        torch.testing.assert_close(force[0, 0] / force[0, 0].norm(), normal[0, 0])
        self.assertEqual(force[1:].count_nonzero().item(), 0)

    def test_falling_grain_lands_and_can_leave(self):
        normal = torch.tensor([0., 0., 1.])
        velocity = torch.zeros(3)
        z = torch.tensor(.85)
        dt, mass, r = .02, 6., .1
        for _ in range(100):
            gap = z - .5 - r
            force, _ = contact_wrench(normal, gap, torch.tensor(True), velocity, torch.zeros(3),
                                      r, mass, dt, 9.81)
            if gap > 0:
                self.assertEqual(force.count_nonzero().item(), 0)
            velocity += (force / mass - 9.81 * normal) * dt
            z += velocity[2] * dt
        self.assertAlmostEqual(z.item(), .6, places=3)
        self.assertAlmostEqual(velocity[2].item(), 0., places=3)
        for enabled, gap, vz in [(True, -.001, 2.), (False, -.01, -.1), (True, .05, -1.)]:
            force, torque = contact_wrench(normal, torch.tensor(gap), torch.tensor(enabled),
                                          torch.tensor([0., 0., vz]), torch.zeros(3), r, mass, dt, 9.81)
            self.assertEqual(force.count_nonzero().item() + torque.count_nonzero().item(), 0)

    def test_contact_friction_resists_slip_and_spins_clod(self):
        normal = torch.tensor([0., 0., 1.])
        force, torque = contact_wrench(normal, torch.tensor(-.001), torch.tensor(True),
                                      torch.tensor([1., 0., 0.]), torch.zeros(3), .1, 6., .02, 9.81)
        self.assertLess(force[0], 0.)
        self.assertLessEqual(abs(force[0]), .5 * force[2])
        self.assertGreater(torque[1], 0.)
        torch.testing.assert_close(torque[1], -.1 * force[0])

    def test_surface_support_uses_mass_of_each_lane_for_all_clods(self):
        normals = torch.tensor([0., 0., 1.]).expand(2, 3, 3)
        gaps = torch.zeros(2, 3)
        masses = torch.tensor([[5.], [8.]])
        force, _ = contact_wrench(normals, gaps, gaps == 0, torch.zeros_like(normals),
                                  torch.zeros_like(normals), .1, masses, .02, 9.81)
        torch.testing.assert_close(force[..., 2], (masses * 9.81).expand_as(gaps))
