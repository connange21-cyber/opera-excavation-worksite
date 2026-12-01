import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from Experiments.IsaacPivot.policy import WorksitePolicy, save_unity
from Experiments.IsaacPivot.train import arguments
from .fee_model import load_settings, sample_soil, TRAINING_SOIL_PRESET


class TrainingSoilSettingsTest(unittest.TestCase):
    def resolved(self, flags, step="4A-2"):
        args = arguments(["--step", step, "--fee", *flags])
        return load_settings(args.fee_settings, training_preset=getattr(args, "fee_training_preset", None),
                             refresh_motion=args.fee_refresh_motion, preview_soil=args.preview_soil)

    def test_new_runs_and_resume_draw_material_but_preview_fixes_three_properties(self):
        fresh = self.resolved([])
        self.assertEqual(fresh["mound_height_m"], [.70, 1.40])
        self.assertEqual(fresh["unit_weight_kn_m3_range"], [16., 22.])
        self.assertEqual((fresh["zone_area_scale"], fresh["pit_depth_scale"]), (2., 2.))
        self.assertEqual(fresh["mound_radius_scale"], 1.25)
        self.assertEqual(fresh["zone_min_gap_m"], 1.)
        self.assertEqual((fresh["swing_rate_deg_s"], fresh["turn_rate_deg_s"]), (15., 7.))
        self.assertTrue(fresh["match_track_turn_rate"])
        samples = [sample_soil(fresh, 42, episode) for episode in range(24)]
        self.assertEqual(samples, [sample_soil(fresh, 42, episode) for episode in range(24)])
        for sample in samples:
            self.assertTrue(16 <= sample.density_kg_m3 * fresh["gravity_m_s2"] / 1000 <= 22)
            self.assertTrue(0 <= sample.cohesion_pa <= 60_000)
            self.assertTrue(15 <= sample.friction_deg <= 45)
        for field in ("density_kg_m3", "cohesion_pa", "friction_deg"):
            self.assertGreater(len({getattr(sample, field) for sample in samples}), 1)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = dict(load_settings(), density_kg_m3=1550., turn_rate_deg_s=15.)
            old.pop("failure_angle_model")
            old.pop("failure_angle_reference")
            old.pop("zone_area_scale")
            old.pop("zone_min_gap_m")
            old.pop("mound_radius_scale")
            old.pop("pit_depth_scale")
            old.pop("interface_friction_rad_range")
            old.pop("swing_rate_deg_s")
            old.pop("match_track_turn_rate")
            (root / "fee-settings.json").write_text(json.dumps(old), encoding="utf-8")
            policy = save_unity(root / "checkpoints/episode-12/policy.bin", WorksitePolicy("scoop", fee=True), 12)
            preview = self.resolved(["--preview", str(policy)])
            self.assertNotIn("failure_angle_reference", preview)
            self.assertNotIn("zone_area_scale", preview)
            self.assertNotIn("zone_min_gap_m", preview)
            self.assertNotIn("mound_radius_scale", preview)
            self.assertNotIn("pit_depth_scale", preview)
            self.assertEqual(preview["turn_rate_deg_s"], 15.)
            self.assertNotIn("swing_rate_deg_s", preview)
            self.assertNotIn("match_track_turn_rate", preview)
            preview_material = sample_soil(preview, 42)
            self.assertAlmostEqual(preview_material.density_kg_m3, 19_000 / old["gravity_m_s2"])
            self.assertEqual((preview_material.cohesion_pa, preview_material.friction_deg), (30_000, 30))
            self.assertEqual(preview_material.interface_friction_rad, math.radians(12))
            pivot = save_unity(root / "pivot.bin", WorksitePolicy("pivot", fee=True), 12)
            pivot_resume = self.resolved(["--resume", str(pivot)], step="2-1")
            self.assertEqual((pivot_resume["swing_rate_deg_s"], pivot_resume["turn_rate_deg_s"]), (15., 7.))
            self.assertTrue(pivot_resume["match_track_turn_rate"])
            self.assertEqual(pivot_resume["density_kg_m3"], old["density_kg_m3"])
            resumed = self.resolved(["--resume", str(policy)])
            self.assertEqual(resumed["failure_angle_model"], "vt_6_11")
            self.assertEqual(resumed["failure_angle_reference"], "horizontal")
            self.assertEqual((resumed["zone_area_scale"], resumed["pit_depth_scale"]), (2., 2.))
            self.assertEqual(resumed["mound_radius_scale"], 1.25)
            self.assertEqual(resumed["zone_min_gap_m"], 1.)
            self.assertEqual((resumed["swing_rate_deg_s"], resumed["turn_rate_deg_s"]), (15., 7.))
            self.assertTrue(resumed["match_track_turn_rate"])
            self.assertEqual(resumed["interface_friction_rad_range"], [.2, .4])
            self.assertEqual(resumed["profiles"], fresh["profiles"])
            self.assertEqual(resumed["mound_height_m"], fresh["mound_height_m"])
            self.assertEqual([sample_soil(resumed, 42, i) for i in range(24)], samples)
            (root / "fee-settings.json").write_text(json.dumps(resumed), encoding="utf-8")
            manual = self.resolved(["--preview", str(policy), "--preview-soil", "17.2", "0", "0"])
            for seed in (42, 101):
                for i in range(3):
                    actual = sample_soil(manual, seed, i)
                    self.assertAlmostEqual(actual.density_kg_m3, 17_200 / resumed["gravity_m_s2"])
                    self.assertEqual((actual.cohesion_pa, actual.friction_deg), (0, 0))
            self.assertEqual(json.loads((root / "fee-settings.json").read_text()), resumed)

    def test_explicit_settings_and_height_validation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            explicit = dict(load_settings(), mound_height_m=[1.1, 1.1])
            path.write_text(json.dumps(explicit), encoding="utf-8")
            self.assertEqual(self.resolved(["--fee-settings", str(path)]), explicit)
            self.assertEqual(self.resolved(["--fee-settings", str(TRAINING_SOIL_PRESET)]), self.resolved([]))
            for bounds in ([-1, 1], [2, 1], [0, float("inf")], [False, 1], [1], "1,2"):
                path.write_text(json.dumps({"mound_height_m": bounds}), encoding="utf-8")
                with self.subTest(bounds=bounds), self.assertRaisesRegex(ValueError, "mound_height_m"):
                    load_settings(path)
            for bounds in ([.4, .2], [0., math.pi/2], [0., math.nan], [-.2, .4], [True, .4], [.2]):
                path.write_text(json.dumps({"interface_friction_rad_range": bounds}), encoding="utf-8")
                with self.subTest(bounds=bounds), self.assertRaisesRegex(ValueError, "interface_friction_rad_range"):
                    load_settings(path)
