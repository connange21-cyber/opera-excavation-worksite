from dataclasses import replace
import math
import unittest

import torch

from .fee_model import (
    SoilMaterial, cutting_force_batch_n, cutting_force_n, load_settings,
    reaction_components, sample_soil, wedge_factors_batch,
)


class EarthmovingForceTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_settings()

    def test_edge_tooth_buried_on_shoulder_with_center_dry(self):
        from Experiments.IsaacPivot.asset_model import TOOTH_LATERAL_M
        from Experiments.IsaacPivot.soil_task_model import WorksiteSoil

        soil = WorksiteSoil(2, "cpu")
        # One sloping bank next to one independent flat lane.
        soil.height[0] = soil.positions[None, :]
        points = torch.zeros((2, len(TOOTH_LATERAL_M), 3))
        points[:, :, 1] = torch.tensor(TOOTH_LATERAL_M)
        points[:, :, 2] = .20
        depth = (soil.surface_height(points) - points[:, :, 2]).clamp_min(0)
        torch.testing.assert_close(depth[0], torch.tensor([0., 0., 0., 0., .08]), atol=1e-6, rtol=0.)
        self.assertFalse(depth[1].any())
        torch.testing.assert_close(soil.surface_height(points)[:, 2], soil.surface_height(points[:, 2]))

        material = SoilMaterial("test", 2000., 22., 1600.)
        actual = cutting_force_batch_n(self.cfg, depth, material.cohesion_pa, torch.full((2,), material.friction_deg),
                                       material.density_kg_m3)
        expected = cutting_force_n(self.cfg, material, .08) / len(TOOTH_LATERAL_M)
        self.assertAlmostEqual(actual[0].item(), expected, delta=.003)
        self.assertEqual(actual[1].item(), 0.)

    def test_rankine_passive_force_closed_form(self):
        # Independent analytic check for a smooth vertical blade and level ground.
        cfg = dict(self.cfg, rake_deg=90., interface_friction_deg=0., surcharge_pa=700.)
        d = .32
        for phi in (0., 30.):
            material = SoilMaterial("analytic", 4100., phi, 1750.)
            kp = math.tan(math.pi/4 + math.radians(phi)/2)**2
            expected = cfg["blade_width_m"] * (
                .5 * material.density_kg_m3 * cfg["gravity_m_s2"] * d**2 * kp
                + 2 * material.cohesion_pa * d * math.sqrt(kp) + cfg["surcharge_pa"] * d * kp)
            self.assertAlmostEqual(cutting_force_n(cfg, material, d), expected, places=8)
            batch_value = cutting_force_batch_n(cfg, torch.tensor([d], dtype=torch.float64),
                                               material.cohesion_pa, torch.tensor([phi], dtype=torch.float64),
                                               material.density_kg_m3).item()
            self.assertAlmostEqual(batch_value, expected, places=8)

    def test_seed_replay_and_randomization(self):
        a = [sample_soil(self.cfg, 42, i) for i in range(24)]
        self.assertEqual(a[::-1], [sample_soil(self.cfg, 42, i) for i in reversed(range(24))])
        self.assertNotEqual(a, [sample_soil(self.cfg, 41, i) for i in range(24)])
        self.assertEqual({s.profile for s in a}, {"loose", "firm"})
        self.assertEqual(len({s.friction_deg for s in a}), len(a))
        self.assertEqual(len({s.cohesion_pa for s in a}), len(a))
        self.assertAlmostEqual(a[0].cohesion_pa, 1879.0782392024994)  # Unity parity fixture
        self.assertAlmostEqual(a[0].friction_deg, 22.598591804504395)
        with self.assertRaises(ValueError):
            sample_soil(self.cfg, 0, profile="missing")

    def test_capacity_depends_on_material_and_depth(self):
        weak, strong = [sample_soil(self.cfg, 42, profile=p) for p in ("loose", "firm")]
        low = cutting_force_n(self.cfg, weak, .2)
        high = cutting_force_n(self.cfg, strong, .2)
        self.assertLess(low, 4000.)  # identically applied 4 kN cuts one material only
        self.assertGreater(high, 4000.)
        self.assertEqual(cutting_force_n(self.cfg, strong, -.1), 0.)
        self.assertGreater(cutting_force_n(self.cfg, weak, .21), low)
        self.assertGreater(cutting_force_n(self.cfg, replace(weak, friction_deg=31.), .2), low)
        opposing, up = reaction_components(self.cfg)
        self.assertAlmostEqual(math.hypot(opposing, up), 1.)
        self.assertGreater(opposing, 0.)
        self.assertLess(up, 0.)  # subvertical blade lifts the wedge, which loads its face downwards

    def test_batched_and_cached_capacities_match_scalar(self):
        soils = [sample_soil(self.cfg, 123, i) for i in range(16)]
        c = torch.tensor([s.cohesion_pa for s in soils])
        phi = torch.tensor([s.friction_deg for s in soils])
        depth = torch.linspace(-.1, .5, steps=len(soils))
        args = (self.cfg, depth, c, phi, self.cfg["density_kg_m3"])
        expected = torch.tensor([cutting_force_n(self.cfg, s, d.item()) for s, d in zip(soils, depth)])
        torch.testing.assert_close(cutting_force_batch_n(*args), expected)
        factors = wedge_factors_batch(self.cfg, phi)
        torch.testing.assert_close(cutting_force_batch_n(*args, factors=factors), expected)


if __name__ == "__main__":
    unittest.main()
