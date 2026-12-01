from dataclasses import replace
import math
from types import SimpleNamespace
import unittest

import torch

from .fee_model import (
    SoilMaterial, contact_angles, cutting_force_batch_n, cutting_force_n, load_settings,
    reaction_components, sample_soil, solve_wedge_batch, wedge_factors_batch,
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

    def test_live_rake_on_level_uphill_and_downhill_contacts(self):
        # Same working face at three neighbouring teeth; only the ground tangent changes.
        for device in (("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)):
            def tensor(values):
                return torch.tensor(values, dtype=torch.float64, device=device)
            pitch = math.radians(55.)
            face = tensor([[-math.cos(pitch), 0., math.sin(pitch)]])
            direction = tensor([[1., 0.]])
            bank = math.tan(math.radians(20.))
            gradient = tensor([[[0., .4], [bank, .4], [-bank, .4]]])
            rake, slope, measured, h, v = contact_angles(
                face, direction, gradient, include_reaction=True, interface_friction_deg=12.)
            torch.testing.assert_close(rake, tensor([[55., 75., 35.]]))
            torch.testing.assert_close(slope, tensor([[0., 20., -20.]]))
            self.assertTrue(measured.all())
            reverse_rake, reverse_slope, _, reverse_h, _ = contact_angles(
                face, -direction, gradient, include_reaction=True, interface_friction_deg=12.)
            torch.testing.assert_close(reverse_rake, rake)
            torch.testing.assert_close(reverse_slope, -slope)
            torch.testing.assert_close(h, torch.full_like(h, math.sin(math.radians(67.))))
            torch.testing.assert_close(v, torch.full_like(v, -math.cos(math.radians(67.))))
            torch.testing.assert_close(reverse_h, torch.full_like(reverse_h, math.sin(math.radians(43.))))
            phi = tensor([25.])
            cfg = dict(self.cfg, failure_angle_reference="surface")
            ng, nc, nq, beta, valid = solve_wedge_batch(cfg, rake, phi, surface_slope_deg=slope)
            self.assertTrue(valid.all())
            torch.testing.assert_close(beta, tensor([[44., 34., 54.]]))
            torch.testing.assert_close(ng, tensor([[1.166365, 1.341648, 1.307205]]), atol=1e-5, rtol=0.)
            torch.testing.assert_close(nc, tensor([[1.878163, 2.898361, 1.384715]]), atol=1e-5, rtol=0.)
            torch.testing.assert_close(nq, 2 * ng)
            force = .70 * (1600. * 9.81 * .20**2 * ng + 2000. * .20 * nc)
            horizontal = force * h
            torch.testing.assert_close(horizontal, tensor([[955.934, 1289.792, 885.729]]), atol=.01, rtol=0.)

    def test_upright_face_on_steep_bank_rejects_nonforward_approximation(self):
        bank = math.tan(math.radians(62.))
        slopes = torch.tensor([[[bank, 0.], [-bank, 0.]]], dtype=torch.float64)
        rake, slope, measured, h, v = contact_angles(
            slopes.new_tensor([[0., 0., 1.]]), slopes.new_tensor([[1., 0.]]), slopes,
            include_reaction=True, interface_friction_deg=12.)
        self.assertTrue(measured.all())
        torch.testing.assert_close(rake, torch.full_like(rake, 28.))
        torch.testing.assert_close(h, torch.full_like(h, math.cos(math.radians(12.))))
        torch.testing.assert_close(v, torch.full_like(v, math.sin(math.radians(12.))))
        cfg = dict(self.cfg, failure_angle_reference="surface")
        ng, nc, _, beta, valid = solve_wedge_batch(cfg, rake, rake.new_tensor([25.]), surface_slope_deg=slope)
        self.assertEqual(valid.tolist(), [[False, True]])
        torch.testing.assert_close(beta, rake.new_tensor([[0., 57.5]]))
        horizontal = .70 * (1600. * 9.81 * .20**2 * ng + 2000. * .20 * nc) * h
        torch.testing.assert_close(horizontal, rake.new_tensor([[0., 985.145]]), rtol=0., atol=.01)

        horizontal_rake, actual_slope, measured = contact_angles(
            slopes.new_tensor([[0., 0., 1.]]), slopes.new_tensor([[1., 0.]]), slopes, horizontal_reference=True)
        torch.testing.assert_close(horizontal_rake, slopes.new_tensor([[90., 90.]]))
        torch.testing.assert_close(actual_slope, slope)
        ng, nc, _, beta, valid = solve_wedge_batch(
            self.cfg, horizontal_rake, rake.new_tensor([25.]), surface_slope_deg=actual_slope)
        self.assertTrue((measured & valid).all())
        torch.testing.assert_close(beta, slopes.new_tensor([[26.5, 26.5]]))
        force = .70 * (1600. * 9.81 * .20**2 * ng + 2000. * .20 * nc) * h
        torch.testing.assert_close(force, slopes.new_full((1, 2), 2002.901), rtol=0., atol=.01)

    def test_archived_minimum_ng_keeps_original_forward_plane_search(self):
        rake = torch.tensor([90., 90.], dtype=torch.float64)
        cfg = dict(self.cfg, failure_angle_model="minimum_ng", failure_angle_reference="surface",
                   interface_friction_deg=0.)
        ng, nc, nq, beta, valid = solve_wedge_batch(
            cfg, rake, torch.zeros_like(rake), surface_slope_deg=rake.new_tensor([62., 89.5]))
        self.assertEqual(valid.tolist(), [True, False])
        self.assertEqual(beta.tolist(), [27., 0.])
        self.assertEqual((ng[1].item(), nc[1].item(), nq[1].item()), (0., 0., 0.))

    def test_pose_controls_factors_with_identical_soil_and_grade(self):
        pitches = torch.deg2rad(torch.tensor([35., 55., 75.], dtype=torch.float64))
        face = torch.stack((-torch.cos(pitches), torch.zeros_like(pitches), torch.sin(pitches)), dim=-1)
        drive = torch.tensor([[1., 0.]], dtype=face.dtype).expand(3, -1)
        rake, _, _, h, _ = contact_angles(face, drive, torch.zeros_like(drive),
                                          include_reaction=True, interface_friction_deg=12.)
        ng, nc, nq, _, _ = solve_wedge_batch(self.cfg, rake, torch.full_like(rake, 25.))
        resultant = cutting_force_batch_n(self.cfg, torch.full_like(rake, .2), 2000.,
                                          torch.full_like(rake, 25.), 1600., factors=(ng, nc, nq))
        horizontal = resultant * h
        torch.testing.assert_close(horizontal, rake.new_tensor([703.724, 955.934, 1399.259]), atol=.01, rtol=0.)
        # An edge pointing straight across the cut has no working-face direction in the section.
        _, _, measured = contact_angles(face.new_tensor([[0., 1., 0.]]), drive[:1], drive[:1] * 0.)
        self.assertFalse(measured.any())

    def test_seed_replay_and_randomization(self):
        a = [sample_soil(self.cfg, 42, i) for i in range(24)]
        self.assertEqual(a[::-1], [sample_soil(self.cfg, 42, i) for i in reversed(range(24))])
        self.assertNotEqual(a, [sample_soil(self.cfg, 41, i) for i in range(24)])
        self.assertEqual({s.profile for s in a}, {"loose", "firm"})
        self.assertEqual(len({s.friction_deg for s in a}), len(a))
        self.assertEqual(len({s.cohesion_pa for s in a}), len(a))
        self.assertAlmostEqual(a[0].cohesion_pa, 1879.0782392024994)  # Unity parity fixture
        self.assertAlmostEqual(a[0].friction_deg, 22.598591804504395)
        self.assertAlmostEqual(a[0].interface_friction_rad, .2245586395263672)
        self.assertTrue(all(.2 <= s.interface_friction_rad < .4 for s in a))
        self.assertEqual(len({s.interface_friction_rad for s in a}), len(a))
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

    def test_unit_weight_draw_changes_density_using_configured_gravity(self):
        settings = {**self.cfg, "unit_weight_kn_m3_range": [16., 22.], "gravity_m_s2": 10.}
        old = [sample_soil(self.cfg, 42, i) for i in range(12)]
        draws = [sample_soil(settings, 42, i) for i in range(12)]
        self.assertEqual(len({m.density_kg_m3 for m in draws}), len(draws))
        for i, (original, draw) in enumerate(zip(old, draws)):
            self.assertEqual(draw, sample_soil(settings, 42, i))
            self.assertTrue(1600 <= draw.density_kg_m3 < 2200)
            self.assertEqual(original, replace(draw, density_kg_m3=original.density_kg_m3))
        constant = {**settings, "unit_weight_kn_m3_range": [19., 19.]}
        self.assertEqual(sample_soil(constant, 12).density_kg_m3, 1900.)

    def test_batched_and_cached_capacities_match_scalar(self):
        soils = [sample_soil(self.cfg, 123, i) for i in range(16)]
        c = torch.tensor([s.cohesion_pa for s in soils])
        phi = torch.tensor([s.friction_deg for s in soils])
        depth = torch.linspace(-.1, .5, steps=len(soils))
        args = (self.cfg, depth, c, phi, self.cfg["density_kg_m3"])
        delta = torch.tensor([s.interface_friction_rad for s in soils])
        expected = torch.tensor([cutting_force_n(self.cfg, s, d.item()) for s, d in zip(soils, depth)])
        torch.testing.assert_close(cutting_force_batch_n(*args, interface_friction_rad=delta), expected)
        factors = wedge_factors_batch(self.cfg, phi, interface_friction_rad=delta)
        torch.testing.assert_close(cutting_force_batch_n(*args, factors=factors), expected)

    def test_each_wet_tooth_uses_its_own_rake_and_lane_material(self):
        angles = torch.tensor([[30., 50., 80.], [20., 60., 70.]], dtype=torch.float64)
        depths = angles.new_tensor([[.16, .28, 0.], [0., .08, .14]])
        soils = [SoilMaterial("A", 2000., 25., 1600., .2), SoilMaterial("B", 900., 31., 1780., .4)]
        c, phi, density = [angles.new_tensor([getattr(m, key) for m in soils])
                           for key in ("cohesion_pa", "friction_deg", "density_kg_m3")]
        delta = angles.new_tensor([m.interface_friction_rad for m in soils])
        ng, nc, nq, beta, valid = solve_wedge_batch(self.cfg, angles, phi, interface_friction_rad=delta)
        self.assertTrue(valid.all())
        torch.testing.assert_close(beta, 90 - .5 * (angles + phi[:, None] + torch.rad2deg(delta)[:, None]))
        factors = ng, nc, nq
        forces = cutting_force_batch_n(self.cfg, depths, c, phi, density, factors=factors, per_strip=True)
        expected = [[cutting_force_n(self.cfg, m, d.item(), a.item()) / 3
                     for d, a in zip(depths[i], angles[i])] for i, m in enumerate(soils)]
        torch.testing.assert_close(forces, angles.new_tensor(expected))
        torch.testing.assert_close(forces.sum(1), cutting_force_batch_n(self.cfg, depths, c, phi, density,
                                                                        factors=factors))

    def test_contact_reset_keeps_neighbor_delta_and_uses_it_in_reaction_direction(self):
        from .rig import SoilBladeContact

        world = SimpleNamespace(device="cpu", snap={"tip_position": torch.zeros(2, 3)})
        contact = SoilBladeContact(world, self.cfg)
        soils = [sample_soil(self.cfg, 42, i) for i in range(3)]
        contact.reset([0, 1], soils[:2])
        contact.reset([0], [soils[2]])
        delta = torch.tensor([soils[2].interface_friction_rad, soils[1].interface_friction_rad])
        torch.testing.assert_close(contact.interface_friction_rad, delta)
        face = torch.tensor([[-.5, 0., math.sqrt(.75)]]).repeat(2, 1)
        _, _, valid, horiz, vert = contact_angles(
            face, torch.tensor([[1., 0.]]).repeat(2, 1), torch.zeros(2, 3, 2),
            include_reaction=True, interface_friction_rad=contact.interface_friction_rad)
        self.assertTrue(valid.all())
        expected = math.radians(60) + delta[:, None].expand_as(horiz)
        torch.testing.assert_close(horiz, torch.sin(expected))
        torch.testing.assert_close(vert, -torch.cos(expected))


if __name__ == "__main__":
    unittest.main()
