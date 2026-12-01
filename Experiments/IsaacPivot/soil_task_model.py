"""Conservative, GPU-vectorized heightfield and bucket surrogate for Worksite stage 4.

Coordinates are environment-local Isaac metres (x forward, y left, z up). The
rigid-body simulator supplies tooth motion and bucket attitude. This model exchanges
volume between a raster and a 75 L bucket; it does not apply granular reaction
forces to the articulation. Released material lands directly beneath the lip.
"""
import math

import torch


GRID_SIZE = 128
CELL_SIZE_M = 0.25
LOW_XY_M = -16.
CELL_AREA = CELL_SIZE_M ** 2
BOX_WIDTH = 2.9
BUCKET_CAPACITY_M3 = .075


class WorksiteSoil:
    def __init__(self, num_envs, device, *, zone_area_scale=1., zone_min_gap_m=0.,
                 mound_radius_scale=1., pit_depth_scale=1., map_scale=1):
        self.zone_length_scale = math.sqrt(zone_area_scale)
        self.box_width = BOX_WIDTH * self.zone_length_scale
        self.zone_min_gap_m = zone_min_gap_m
        self.mound_radius_scale = mound_radius_scale
        self.pit_depth_scale = pit_depth_scale
        self.grid_size = GRID_SIZE * map_scale
        self.low_xy = LOW_XY_M * map_scale
        self.positions = self.low_xy + (torch.arange(self.grid_size, device=device) + .5) * CELL_SIZE_M
        self.height = self.positions.new_zeros((num_envs, self.grid_size, self.grid_size))
        # Deposited layers lie above native soil. Track their A fraction on subsequent passes.
        self._deposited = torch.zeros_like(self.height)
        self._deposited_a = torch.zeros_like(self.height)
        self.payload_m3 = self.positions.new_zeros(num_envs)
        self.payload_a_m3 = torch.zeros_like(self.payload_m3)
        self.net_cut_m3 = torch.zeros_like(self.payload_m3)
        self.net_fill_m3 = torch.zeros_like(self.payload_m3)
        self.retained_a_in_b_m3 = torch.zeros_like(self.payload_m3)
        self.escaped_m3 = torch.zeros_like(self.payload_m3)
        self.cut_grid_m3 = self.positions.new_zeros((num_envs, 16))
        self.fill_grid_m3 = torch.zeros_like(self.cut_grid_m3)
        self.cut_center = self.positions.new_zeros((num_envs, 2))
        self.fill_center = torch.zeros_like(self.cut_center)
        self._lanes = torch.arange(num_envs, device=device)[:, None]
        axis = torch.arange(5, device=device)
        self._patch_x, self._patch_y = (v.flatten() for v in torch.meshgrid(axis, axis, indexing="ij"))
        self._subcell_starts = self.positions.new_tensor([-.5, -.25, 0., .25]) * self.box_width

    def _grid_overlap(self, coordinates, center):
        """Fraction of each 25 cm cell's width inside each of the four observation bins."""
        left = coordinates[:, :, None] - CELL_SIZE_M / 2
        start = center[:, None, None] + self._subcell_starts
        return (torch.minimum(left + CELL_SIZE_M, start + self.box_width / 4)
                - torch.maximum(left, start)).clamp_min(0) / CELL_SIZE_M

    def _initial_remaining(self, height, zone):
        # Unity grid order: +world forward (Isaac +x) by row; +world right (-y) by column.
        coord = self.positions.expand(len(zone), -1)
        wx = self._grid_overlap(coord, zone[:, 0])
        wy = self._grid_overlap(coord, zone[:, 1]).flip(-1)
        return (wx.transpose(1, 2).bmm(height).bmm(wy) * CELL_AREA).reshape(-1, 16)

    def reset(self, ids, cut_center, fill_center, mound_center, mound_radius, mound_height, pit_radius, pit_depth):
        """Place Unity's quartic mound and pit in the selected environments, preserving all other lanes."""
        ids = torch.as_tensor(ids, device=self.height.device, dtype=torch.long).reshape(-1)
        def profile(center, radius):
            radius = torch.as_tensor(radius, device=self.height.device).reshape(-1, 1)
            dx2 = ((self.positions - center[:, :1]) / radius).square()
            dy2 = ((self.positions - center[:, 1:2]) / radius).square()
            return (1 - dx2[:, :, None] - dy2[:, None, :]).clamp_min(0).square()

        mound_height = torch.as_tensor(mound_height, device=self.height.device).reshape(-1, 1, 1)
        pit_depth = torch.as_tensor(pit_depth, device=self.height.device).reshape(-1, 1, 1)
        height = profile(mound_center, mound_radius) * mound_height - profile(fill_center, pit_radius) * pit_depth
        self.height[ids] = height
        self.cut_center[ids] = cut_center[:, :2]
        self.fill_center[ids] = fill_center[:, :2]
        self.cut_grid_m3[ids] = self._initial_remaining(height.clamp_min(0), cut_center)
        self.fill_grid_m3[ids] = self._initial_remaining((-height).clamp_min(0), fill_center)
        for field in (self._deposited, self._deposited_a, self.payload_m3, self.payload_a_m3,
                      self.net_cut_m3, self.net_fill_m3, self.retained_a_in_b_m3, self.escaped_m3):
            field[ids] = 0

    def surface_height(self, points):
        """Bilinear terrain heights at one point or an array of points per environment."""
        ij = ((points[..., :2] - self.low_xy) / CELL_SIZE_M - .5).nan_to_num().clamp(0, self.grid_size - 1)
        lo = ij.long()
        hi = (lo + 1).clamp_max(self.grid_size - 1)
        x, y = (ij - lo).unbind(-1)
        lane = self._lanes if points.ndim == 3 else self._lanes[:, 0]
        near = torch.lerp(self.height[lane, lo[..., 0], lo[..., 1]], self.height[lane, hi[..., 0], lo[..., 1]], x)
        far = torch.lerp(self.height[lane, lo[..., 0], hi[..., 1]], self.height[lane, hi[..., 0], hi[..., 1]], x)
        return torch.lerp(near, far, y)

    def step(self, previous_tip, tip, bucket_angle, active, dt, *, bucket_quat=None):
        """Integrate one physics interval. Inputs are measured positions and actual angles in radians."""
        # A disabled lane may carry a non-finite terminal pose while other excavators
        # keep stepping. Clear it before arithmetic, as multiplying NaN by zero propagates it.
        active = active & torch.isfinite(previous_tip).all(1) & torch.isfinite(tip).all(1)
        if bucket_quat is not None:
            active &= torch.isfinite(bucket_quat).all(1)
            bucket_quat = torch.where(active[:, None], bucket_quat, 0.)
        else:
            active &= torch.isfinite(bucket_angle.reshape(-1))
            bucket_angle = torch.where(active, bucket_angle.reshape(-1), 0.)
        tip = torch.where(active[:, None], tip, 0.)
        previous_tip = torch.where(active[:, None], previous_tip, 0.)
        # Work only on the 5x5 cells around each bucket. Indices remain unique at map edges.
        corner = (((tip[:, :2] - self.low_xy) / CELL_SIZE_M).floor().long() - 2).clamp(0, self.grid_size - 5)
        ix, iy = corner[:, :1] + self._patch_x, corner[:, 1:] + self._patch_y
        locations = (self._lanes, ix, iy)
        x, y = self.positions[ix], self.positions[iy]
        dx, dy = x - tip[:, :1], y - tip[:, 1:2]
        before = self.height[locations]
        travel = tip - previous_tip
        if bucket_quat is None:
            # Planar callers without a rigid-body quaternion supply world bucket pitch.
            side_x, side_y = torch.zeros_like(tip[:, 0]), torch.ones_like(tip[:, 0])
            mouth_down = bucket_angle.reshape(-1).cos()
        else:
            w, qx, qy, qz = bucket_quat.unbind(1)
            side_x, side_y = 2 * (qx*qy - w*qz), 1 - 2 * (qx.square() + qz.square())
            # The open face of the Isaac bucket points towards local -Z (asset_model.REAR).
            mouth_down = 1 - 2 * (qx.square() + qy.square())
        side_norm = (side_x.square() + side_y.square()).sqrt().clamp_min(1e-6)
        side_x, side_y = side_x / side_norm, side_y / side_norm
        width_offset = (dx * side_x[:, None] + dy * side_y[:, None]).abs()
        fore_offset = (dx * side_y[:, None] - dy * side_x[:, None]).abs()
        across = (travel[:, 0] * side_x + travel[:, 1] * side_y).abs()
        along = (travel[:, 0] * side_y - travel[:, 1] * side_x).abs()
        # Approximately 0.7 m cutting edge. Movement through material displaces a swept
        # volume; holding an embedded tooth or simply lifting vertically cannot dig.
        footprint = ((.35 + CELL_SIZE_M/2 - width_offset) / CELL_SIZE_M).clamp(0, 1)
        footprint *= ((.12 + CELL_SIZE_M/2 - fore_offset) / CELL_SIZE_M).clamp(0, 1)
        advance = along + .15 * across + (-travel[:, 2]).clamp_min(0)
        penetration = (before - tip[:, 2:3]).clamp_min(0)
        # Match Unity terrain's 4 m height range around grade. One tracked particle (r=.1 m)
        # can be created per Unity physics tick (.02 s) on a valid cutting contact.
        proposed = torch.minimum(penetration, advance[:, None]).minimum((before + 2).clamp_min(0))
        proposed *= footprint * CELL_AREA
        in_map = ((tip[:, :2] >= self.low_xy) & (tip[:, :2] < -self.low_xy)).all(dim=1)
        free = (BUCKET_CAPACITY_M3 - self.payload_m3).clamp_min(0)
        max_cut = free.clamp_max((4/3 * math.pi * .1**3 / .02) * dt) * (active & in_map)
        cut = proposed * (max_cut / proposed.sum(1).clamp_min(1e-10)).clamp_max(1)[:, None]

        # The tilted mouth empties under gravity. Release only the previous load; dirt
        # that has just been cut cannot simultaneously earn delivery at the same point.
        discharge = (mouth_down / .65).clamp(0, 1) * (BUCKET_CAPACITY_M3 * math.sqrt(9.81/.6) * dt)
        released = torch.minimum(discharge, self.payload_m3) * active
        source_ratio = (self.payload_a_m3 / self.payload_m3.clamp_min(1e-10)).clamp(0, 1)
        spread = (.4 - (dx.square() + dy.square()).sqrt()).clamp_min(0)
        spread /= spread.sum(1, keepdim=True).clamp_min(1e-10)
        deposit = spread * (released * in_map)[:, None]
        deposit_a = deposit * source_ratio[:, None]
        self.escaped_m3 += released * ~in_map

        ax = self._grid_overlap(x, self.cut_center[:, 0])
        ay = self._grid_overlap(y, self.cut_center[:, 1]).flip(-1)
        bx = self._grid_overlap(x, self.fill_center[:, 0])
        by = self._grid_overlap(y, self.fill_center[:, 1]).flip(-1)
        inside_a = (ax.sum(2) * ay.sum(2)).clamp(0, 1)
        inside_b = (bx.sum(2) * by.sum(2)).clamp(0, 1)
        deposited = self._deposited[locations]
        deposited_a = self._deposited_a[locations]
        recut = torch.minimum(cut, deposited)
        recut_a = recut * (deposited_a / deposited.clamp_min(1e-10)).clamp(0, 1)
        collected_a = recut_a + (cut - recut) * inside_a
        self._deposited[locations] = (deposited - recut) + deposit
        self._deposited_a[locations] = (deposited_a - recut_a).clamp_min(0) + deposit_a
        self.payload_m3 += cut.sum(1) - released
        self.payload_a_m3 += collected_a.sum(1) - released * source_ratio
        net = deposit - cut
        self.net_cut_m3 -= (net * inside_a).sum(1)
        self.net_fill_m3 += (net * inside_b).sum(1)
        self.retained_a_in_b_m3 += ((deposit_a - recut_a) * inside_b).sum(1)
        after = before + net / CELL_AREA
        self.height[locations] = after
        # Exact overlap with each world-aligned observation cell, including partial
        # crossings of the A/B boundary and the design grade (z=0).
        cut_remaining = (after.clamp_min(0) - before.clamp_min(0)) * CELL_AREA
        fill_remaining = ((-after).clamp_min(0) - (-before).clamp_min(0)) * CELL_AREA
        self.cut_grid_m3 += ax.transpose(1, 2).bmm(ay * cut_remaining[:, :, None]).flatten(1)
        self.fill_grid_m3 += bx.transpose(1, 2).bmm(by * fill_remaining[:, :, None]).flatten(1)
