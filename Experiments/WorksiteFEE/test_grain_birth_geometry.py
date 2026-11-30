"""Read the authored USD colliders on CPU; physics and a Kit window are unnecessary."""

import math
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path

import torch

from Experiments.IsaacPivot.asset_model import REAR, TOOTH_LATERAL_M, write_asset
from Experiments.IsaacPivot.granular_bucket import inside_bucket, tooth_loading_sites


class GrainBirthGeometryTest(unittest.TestCase):
    def test_loading_sites_clear_the_authored_bucket(self):
        with ExitStack() as stack:
            # The Windows Isaac wheel ships OpenUSD as a Kit extension. Expose
            # this extension directly for a CPU test without starting Isaac.
            if find_spec("pxr") is None:
                isaac = find_spec("isaacsim")
                if isaac is None or os.name != "nt":
                    self.skipTest("OpenUSD Python bindings or the Windows Isaac environment required")
                kit = Path(isaac.origin).parent
                usd = next((kit / "extscache").glob("omni.usd.libs-*"))
                for folder in (kit / "kit", usd / "bin"):
                    stack.enter_context(os.add_dll_directory(str(folder)))
                sys.path.insert(0, str(usd))
                stack.callback(sys.path.remove, str(usd))
            from pxr import Gf, Usd, UsdGeom, UsdPhysics

            path = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "bucket.usda"
            write_asset(path)
            stage = Usd.Stage.Open(str(path))

            def colliders(link):
                prim = stage.GetPrimAtPath(f"/Excavator/{link}")
                return [p for p in prim.GetChildren() if p.HasAPI(UsdPhysics.CollisionAPI)]

            teeth, rear, cheeks = (colliders(link) for link in ("teeth", "rear_shell", "side_shell"))
            self.assertEqual((len(teeth), len(rear), len(cheeks)), (len(TOOTH_LATERAL_M), len(REAR) - 1, 2))
            offsets = torch.tensor(TOOTH_LATERAL_M, dtype=torch.float64)
            rim_x, rim_z = REAR[0][0], -REAR[0][1]
            slope = -rim_z / (1.2300036 - rim_x)
            for radius in (.03, .10, .12):
                sites = tooth_loading_sites(offsets, radius)
                self.assertFalse(inside_bucket(sites).any())
                for x, y, z in sites.tolist():
                    with self.subTest(radius=radius, lateral=y):
                        outward = (rim_z + slope * (x - rim_x) - z) / math.hypot(1, slope)
                        self.assertGreater(outward, 0.)
                        point = Gf.Vec3d(x, y, z)
                        for prim in teeth + rear:
                            matrix = UsdGeom.Xformable(prim).GetLocalTransformation()
                            local = matrix.GetInverse().Transform(point)
                            half = UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
                            # Unit-cube offsets back to metres along each box axis.
                            offsets_m = [max(0., abs(local[i]) - half) * matrix.GetRow3(i).GetLength()
                                         for i in range(3)]
                            self.assertGreater(math.hypot(*offsets_m), radius, str(prim.GetPath()))
                        for cheek in cheeks:
                            # The entire convex hull lies beyond its innermost Y plane.
                            mesh = UsdGeom.Mesh(cheek)
                            transform = mesh.GetLocalTransformation()
                            vertices = [transform.Transform(p) for p in mesh.GetPointsAttr().Get()]
                            sign = math.copysign(1., vertices[0][1])
                            gap = min(sign * p[1] for p in vertices) - sign * y
                            self.assertGreater(gap, radius, str(cheek.GetPath()))
            del stage  # Release the backing file before TemporaryDirectory cleanup on Windows.


if __name__ == "__main__":
    unittest.main()
