import math
import unittest

import torch

from .soil_task_model import BUCKET_CAPACITY_M3, CELL_AREA, WorksiteSoil


class SoilTransferTest(unittest.TestCase):
    def setUp(self):
        self.soil = WorksiteSoil(3, "cpu")
        self.a = torch.tensor([[3., 0., .35]]).repeat(3, 1)
        self.b = torch.tensor([[0., 3., -.05]]).repeat(3, 1)
        self.soil.reset(torch.arange(3), self.a, self.b, self.a, 1., 1., 1., .8)
        self.initial = self.soil.height.clone()
        self.held = torch.ones(3, dtype=torch.bool)
        self.dummy_angles = torch.zeros(3)
        self.curled = torch.tensor([[.5, 0, math.sqrt(.75), 0.]]).repeat(3, 1)
        self.opened = torch.tensor([[1., 0, 0, 0.]]).repeat(3, 1)

    def step(self, previous, tip, orientation=None):
        self.soil.step(previous, tip, self.dummy_angles, self.held, .02,
                       bucket_quat=self.curled if orientation is None else orientation)

    def test_raster_profile_grid_and_stationary_tooth(self):
        self.assertGreater(self.soil.surface_height(self.a).min(), .9)
        self.assertLess(self.soil.surface_height(self.b).max(), -.7)
        torch.testing.assert_close(self.soil.cut_grid_m3.sum(1), self.initial.clamp_min(0).sum((1, 2)) * CELL_AREA)
        torch.testing.assert_close(self.soil.fill_grid_m3.sum(1), (-self.initial).clamp_min(0).sum((1, 2)) * CELL_AREA)
        tip = self.a.clone()
        tip[:, 2] = .15
        self.step(tip, tip)
        elevated = tip.clone()
        elevated[:, 2] = 2
        self.step(tip, elevated)
        self.assertTrue(torch.equal(self.initial, self.soil.height))
        self.assertEqual(self.soil.payload_m3.sum(), 0)

    def test_provenance_delivery_recut_and_conservation(self):
        # First two buckets cut the mound; the third cuts native material outside A.
        tip = self.a.clone()
        tip[:, 2] = .10
        tip[2] = torch.tensor([-3., 0., -.4])
        for i in range(30):
            previous = tip.clone()
            tip[:, 0] += (.032 if i < 15 else -.032)
            self.step(previous, tip)
        self.assertTrue((self.soil.payload_m3 <= BUCKET_CAPACITY_M3 + 1e-6).all())
        self.assertTrue((self.soil.payload_m3 > .06).all())
        torch.testing.assert_close(self.soil.payload_a_m3[:2], self.soil.payload_m3[:2])
        self.assertEqual(self.soil.payload_a_m3[2], 0)
        carried = self.soil.payload_m3.clone()
        # First and third buckets discharge above B. Second bucket discharges outside its footprint.
        drop = self.b.clone()
        drop[:, 2] = 1.1
        drop[1, 0] = -6
        for _ in range(25):
            self.step(drop, drop, self.opened)
        self.assertLess(self.soil.payload_m3.abs().max(), 1e-6)
        torch.testing.assert_close(self.soil.retained_a_in_b_m3, torch.tensor([carried[0], 0, 0]))
        torch.testing.assert_close(self.soil.net_fill_m3, torch.tensor([carried[0], 0, carried[2]]))
        torch.testing.assert_close(self.soil.net_cut_m3, torch.tensor([carried[0], carried[1], 0]))
        # Excavate the top of the same deposited material. Retention must decrease.
        tip = drop.clone()
        tip[:, 2] = -1
        for i in range(8):
            previous = tip.clone()
            tip[:, 0] += (.04 if i < 4 else -.04)
            self.step(previous, tip)
        self.assertGreater(self.soil.payload_a_m3[0], .001)
        self.assertEqual(self.soil.payload_a_m3[2], 0)
        torch.testing.assert_close(self.soil.retained_a_in_b_m3[0] + self.soil.payload_a_m3[0], carried[0])
        residual = (self.soil.height - self.initial).sum((1, 2)) * CELL_AREA + self.soil.payload_m3
        torch.testing.assert_close(residual, torch.zeros(3), rtol=0, atol=2e-6)
        for grid, height, center in ((self.soil.cut_grid_m3, self.soil.height, self.a),
                                     (self.soil.fill_grid_m3, -self.soil.height, self.b)):
            torch.testing.assert_close(grid, self.soil._initial_remaining(height.clamp_min(0), center))

    def test_lane_mask_reset_and_over_boundary(self):
        self.held[1] = False
        tip = self.a.clone()
        tip[:, 2] = .12
        previous = tip.clone()
        previous[:, 0] += .08
        self.step(previous, tip)
        self.assertGreater(self.soil.payload_m3[0], 0)
        self.assertEqual(self.soil.payload_m3[1], 0)
        self.assertTrue(torch.equal(self.soil.height[1], self.initial[1]))
        unchanged = self.soil.height[2].clone()
        self.soil.reset([0], self.a[:1], self.b[:1], self.a[:1], 1., 1., 1., .8)
        self.assertEqual(self.soil.payload_a_m3[0], 0)
        torch.testing.assert_close(self.soil.height[0], self.initial[0])
        self.assertTrue(torch.equal(self.soil.height[2], unchanged))
        outside = tip.clone()
        outside[:, 0] = 20.
        self.step(outside, outside, self.opened)
        self.assertGreater(self.soil.escaped_m3[2], 0)
        self.assertTrue(torch.equal(self.soil.height[2], unchanged))
        self.assertEqual(self.soil.retained_a_in_b_m3[2], 0)

    def test_failed_lane_cannot_contaminate_its_terrain_or_metrics(self):
        healthy_terrain = self.soil.height[0].clone()
        tip = self.a.clone()
        tip[0] = torch.nan
        active = torch.tensor([False, True, True])
        self.soil.step(tip + .02, tip, self.dummy_angles, active, .02, bucket_quat=self.curled)
        self.assertTrue(torch.equal(self.soil.height[0], healthy_terrain))
        self.assertTrue(torch.isfinite(self.soil.surface_height(tip)).all())
        self.assertTrue((self.soil.payload_m3[1:] > 0).all())


if __name__ == "__main__":
    unittest.main()
