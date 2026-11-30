import math
import unittest

import torch

from .asset_model import REAR
from .granular_bucket import from_bucket_local, inside_bucket, spawn_at_mouth, to_bucket_local


class GranularBucketTest(unittest.TestCase):
    def test_open_rim_and_curved_shell(self):
        # Frames match the actual bucketwork authored by asset_model.write_asset.
        points = torch.tensor([[.45, .10, .47], [.45, 0., .85], [.45, 0., .10],
                               [.45, .36, .47], [1.30, 0., .10], [-.20, 0., .47]])
        self.assertEqual(inside_bucket(points).tolist(), [True, False, False, False, False, False])

    def test_pose_maps_physical_clod_centres(self):
        s = math.sqrt(.5)
        quat = torch.tensor([[s, 0., 0., s], [0., 0., 1., 0.]])
        origin = torch.tensor([[5., 4., 2.], [-2., 3., .5]])
        points = torch.tensor([[[1., 0., 0.], [.5, 0., .5]], [[1., 0., 0.], [.5, 0., .5]]])
        expected = torch.tensor([[[5., 5., 2.], [5., 4.5, 2.5]], [[-3., 3., .5], [-2.5, 3., 0.]]])
        torch.testing.assert_close(from_bucket_local(points, origin, quat), expected)
        torch.testing.assert_close(to_bucket_local(expected, origin, quat), points)
        torch.testing.assert_close(to_bucket_local(expected[:, 1], origin, quat), points[:, 1])

    def test_mouth_release_is_outside_and_clear_of_shell(self):
        angle = math.radians(30)
        for radius in (.03, .10, .12):
            points = spawn_at_mouth(torch.tensor([-.5, 0., .5], dtype=torch.float64), radius)
            self.assertFalse(inside_bucket(points).any())
            self.assertTrue((.342 - points[:, 1].abs() > radius).all())
            x, _, z = points[1].tolist()
            along = (x - 1.10) * math.cos(angle) - (z - .09) * math.sin(angle)
            normal = (x - 1.10) * math.sin(angle) + (z - .09) * math.cos(angle)
            clearance = math.hypot(max(0, abs(along) - .125), max(0, abs(normal) - .06))
            self.assertGreater(clearance, radius)
            # With the bucket cupped upside down, falling in world -Z brings the
            # centre into the cavity even when the bucket itself does not move.
            fallen = points.clone()
            fallen[:, 2] += 1.5 * radius + .09
            self.assertTrue(inside_bucket(fallen).all())
            # Closest distance to each finite wear-plate midline; account for thickness
            # and the extension at each end of the plate along its long axis.
            for (ax, az), (bx, bz) in zip(REAR, REAR[1:]):
                az, bz = -az, -bz
                length = math.hypot(bx - ax, bz - az)
                dx, dz = (bx - ax) / length, (bz - az) / length
                position = min(length + .003, max(-.003, (x - ax) * dx + (z - az) * dz))
                clearance = math.hypot(x - (ax + dx * position), z - (az + dz * position)) - .0175
                self.assertGreater(clearance, radius)


if __name__ == "__main__":
    unittest.main()
