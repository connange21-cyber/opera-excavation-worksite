import unittest

import numpy as np

from .grain_soil import GrainSoil


class GrainTerrainTest(unittest.TestCase):
    def setUp(self):
        self.terrain = GrainSoil([3.6, 0], [-2., 3.2])
        self.pose = [1., 0., 0., 0.]

    def test_cut_debits_exact_volume_and_provenance(self):
        t = self.terrain
        before = t.height.copy()
        tip = np.array([3.6, 0., 1.])
        grains = []
        for _ in range(110):
            new_tip = tip - [0., 0., .01]
            grains.extend(t.cut(tip, new_tip, self.pose, 128))
            tip = new_tip
        self.assertGreater(len(grains), 10)
        self.assertAlmostEqual(t.total_cut_m3, (before - t.height).sum() * t.cell_size**2, places=10)
        self.assertAlmostEqual(t.cut_m3, len(grains) * t.grain_volume_m3)
        self.assertAlmostEqual(t.cut_m3, sum(g.source_a_m3 for g in grains))
        self.assertGreaterEqual(t.height.min(), -1e-12)
        self.assertTrue(t.inside_fill([-2., 3.2, 0.]))
        self.assertFalse(t.inside_fill(tip))
        self.assertEqual(t.surface_height(t.fill_center), 0.)

    def test_no_phantom_debit_when_still_withdrawn_or_pool_full(self):
        t = self.terrain
        start = t.height.copy()
        p = np.array([3.6, 0., .2])
        for _ in range(200):
            self.assertEqual(t.cut(p, p, self.pose, 10), [])
        self.assertEqual(t.cut(p, p + [0, 0, .01], self.pose, 10), [])
        self.assertEqual(t.cut(p + [.003, 0, 0], p, self.pose, 10), [])
        self.assertEqual(t.cut(p, [3.6, 0, 1.2], self.pose, 10), [])
        for _ in range(8):
            self.assertEqual(t.cut(p, p + [.2, 0, 0], self.pose, 0), [])
        np.testing.assert_array_equal(start, t.height)
        self.assertEqual(t.total_cut_m3, 0.)

    def test_partially_overlapping_source_is_volume_weighted(self):
        t = GrainSoil([0, 0], [-3., 0], crest_xy=[1.45, 0])
        before = t.height.copy()
        tip = np.array([1.45, 0., 1.])
        grains = []
        for _ in range(40):
            next_tip = tip - [0, 0, .022]
            grains.extend(t.cut(tip, next_tip, self.pose, 10))
            tip = next_tip
        self.assertTrue(grains)
        self.assertGreater(t.cut_m3, 0.)
        self.assertLess(t.cut_m3, t.total_cut_m3)
        self.assertAlmostEqual(t.cut_m3, np.sum((before - t.height) * t._a_fraction) * t.cell_size**2)


if __name__ == "__main__":
    unittest.main()
