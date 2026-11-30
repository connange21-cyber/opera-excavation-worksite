"""Isaac viewport geometry for the stage-4 soil model in the camera's environment."""

import math

import numpy as np
from pxr import Gf, UsdGeom, Vt

from isaaclab.utils.math import quat_apply
from .soil_task_model import BOX_WIDTH


class WorksiteSoilView:
    def __init__(self, world, soil):
        self.soil = soil
        stage = world.scene.stage
        origin = world.scene.env_origins[0].tolist()
        path = "/Visuals/WorksiteSoil"
        parent = UsdGeom.Xform.Define(stage, path)
        parent.AddTranslateOp().Set(Gf.Vec3d(*origin))

        # The physical roadbed remains active. Hide its opaque top in the followed
        # environment so the renderer can show the pit below grade.
        ground = UsdGeom.Imageable(stage.GetPrimAtPath(world.scene.env_prim_paths[0] + "/Ground"))
        ground.MakeInvisible()
        for env_path in world.scene.env_prim_paths[1:]:
            UsdGeom.Imageable(stage.GetPrimAtPath(env_path + "/Ground")).MakeVisible()

        self.mesh = UsdGeom.Mesh.Define(stage, path + "/Surface")
        centers = soil.positions.detach().cpu().numpy()
        self.cell = float(centers[1] - centers[0])
        self.first_center = float(centers[0])
        # Extend the outer samples by half a cell to reach the roadbed's edges.
        xy = np.r_[centers[0] - self.cell / 2, centers, centers[-1] + self.cell / 2]
        side = len(xy)
        self.vertices = np.zeros((side, side, 3), dtype=np.float32)
        self.vertices[..., 0], self.vertices[..., 1] = np.meshgrid(xy, xy, indexing="ij")
        indices = np.arange(side * side, dtype=np.int32).reshape(side, side)[:-1, :-1].ravel()
        faces = np.column_stack((indices, indices + side, indices + side + 1, indices + 1))
        self.mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
        self.mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(indices.size, 4, dtype=np.int32)))
        self.mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        self.colors = self.mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
        self.old_heights = None

        self.outlines = []
        for label, color in (("Cut_A", (0.86, 0.23, 0.06)), ("Fill_B", (0.10, 0.54, 0.91))):
            line = UsdGeom.BasisCurves.Define(stage, path + "/" + label)
            line.CreateTypeAttr(UsdGeom.Tokens.linear)
            line.CreateWrapAttr(UsdGeom.Tokens.periodic)
            line.CreateCurveVertexCountsAttr([64])
            line.CreateWidthsAttr([0.055])
            line.SetWidthsInterpolation(UsdGeom.Tokens.constant)
            line.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            self.outlines.append(line)
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.float32) * (BOX_WIDTH / 2)
        self.ring = np.concatenate([np.linspace(p, q, 16, endpoint=False)
                                    for p, q in zip(corners, np.roll(corners, -1, axis=0))])
        self.zone_centers = None

        # A volume-scaled ellipsoid inside the real bucket shell represents its
        # carried load. Released soil is already represented in Surface.
        self.load = UsdGeom.Sphere.Define(stage, path + "/BucketLoad")
        self.load.CreateRadiusAttr(1.)
        self.load.CreateDisplayColorAttr([Gf.Vec3f(0.40, 0.19, 0.065)])
        self.load_pos = self.load.AddTranslateOp()
        self.load_rot = self.load.AddOrientOp(UsdGeom.XformOp.PrecisionFloat)
        self.load_scale = self.load.AddScaleOp()
        self.load_local = world.tip_local.new_tensor([[0.49, 0., 0.36]])
        self.load.MakeInvisible()

    def set_goals(self, cut, fill):
        self.zone_centers = np.stack((cut[:2].detach().cpu().numpy(), fill[:2].detach().cpu().numpy()))
        self.old_heights = None

    def update(self, state):
        height = self.soil.height[0].detach().cpu().numpy()
        if self.old_heights is None or not np.array_equal(height, self.old_heights):
            self._surface(height)
            self.old_heights = height.copy()
        volume = 0.0 if getattr(self.soil, "physical_grains", False) else float(self.soil.payload_m3[0])
        if volume <= 0:
            if self.load.GetVisibilityAttr().Get() != UsdGeom.Tokens.invisible:
                self.load.MakeInvisible()
            return
        bucket_q = state["bucket_quat"][:1]
        center = state["bucket_position"][:1] + quat_apply(bucket_q, self.load_local)
        self.load_pos.Set(Gf.Vec3d(*center[0].tolist()))
        w, x, y, z = bucket_q[0].tolist()
        self.load_rot.Set(Gf.Quatf(w, x, y, z))
        radius = (volume * 3 / (4 * math.pi)) ** (1 / 3)
        self.load_scale.Set(Gf.Vec3f(1.2 * radius, 1.05 * radius, radius / 1.26))
        if self.load.GetVisibilityAttr().Get() == UsdGeom.Tokens.invisible:
            self.load.MakeVisible()

    def _surface(self, height):
        z = np.pad(height, 1, mode="edge")
        self.vertices[..., 2] = z
        self.mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(self.vertices.reshape(-1, 3)))
        low, high = float(self.vertices[0, 0, 0]), float(self.vertices[-1, -1, 0])
        self.mesh.GetExtentAttr().Set([Gf.Vec3f(low, low, float(z.min())), Gf.Vec3f(high, high, float(z.max()))])
        mix = np.clip(np.abs(z) * 12, 0., 1.).reshape(-1, 1)
        level = np.array((0.23, 0.25, 0.21), dtype=np.float32)
        earth = np.array((0.36, 0.19, 0.085), dtype=np.float32)
        self.colors.Set(Vt.Vec3fArray.FromNumpy(level + mix * (earth - level)))
        for line, center in zip(self.outlines, self.zone_centers):
            xy = self.ring + center
            sample = np.clip((xy - self.first_center) / self.cell, 0., height.shape[0] - 1.0001)
            i, j = sample.astype(np.int32).T
            u, v = sample[:, 0] - i, sample[:, 1] - j
            h = ((1 - u) * ((1 - v) * height[i, j] + v * height[i, j + 1]) +
                 u * ((1 - v) * height[i + 1, j] + v * height[i + 1, j + 1]))
            points = np.column_stack((xy, h + 0.055)).astype(np.float32)
            line.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
