"""Volume-conserving cut emitter for the isolated, single-excavator rigid-grain test.

Z is up. A mound protrudes above a rigid, level roadbed. Receiving zone B is a
mark on that bed: deposited grains remain live PhysX bodies. This module only
releases soil at the cutting edge; it never loads or empties the bucket.
"""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class CutGrain:
    volume_m3: float
    source_a_m3: float
    cut_position_xyz: tuple[float, float, float]


class GrainSoil:
    cell_size = .25
    grid_size = 128
    box_width = 2.9

    def __init__(self, cut_xy, fill_xy, *, crest_xy=None, mound_radius=1.1,
                 mound_height=.8, radius=.1):
        self.cut_center = np.asarray(cut_xy, dtype=float).reshape(2).copy()
        self.fill_center = np.asarray(fill_xy, dtype=float).reshape(2).copy()
        crest = self.cut_center if crest_xy is None else np.asarray(crest_xy, dtype=float).reshape(2)
        if min(radius, mound_radius, mound_height) <= 0:
            raise ValueError("Grain radius, mound radius and height must be positive.")
        self.grain_volume_m3 = 4 * math.pi * radius**3 / 3
        self.positions = (np.arange(self.grid_size) + .5 - self.grid_size / 2) * self.cell_size
        dx = self.positions - crest[0]
        dy = self.positions - crest[1]
        profile = (1 - (dx[:, None]**2 + dy[None, :]**2) / mound_radius**2).clip(0, 1)
        self.height = mound_height * profile**2
        self._pending = np.zeros_like(self.height)
        self._pending_m3 = 0.
        self.total_cut_m3 = 0.
        self.cut_m3 = 0.

        # Native soil cells crossing an A-zone edge contribute their area fraction.
        cell_lo = self.positions - self.cell_size * .5
        zone_lo = self.cut_center - self.box_width * .5
        overlap = (np.minimum(cell_lo[:, None] + self.cell_size, zone_lo + self.box_width)
                   - np.maximum(cell_lo[:, None], zone_lo)).clip(0, self.cell_size) / self.cell_size
        self._a_fraction = overlap[:, 0, None] * overlap[None, :, 1]

    def surface_height(self, point_xy):
        """Bilinearly sample the recorded mound at one XY or XYZ, in metres."""
        return self.surface_height_and_gradient(point_xy)[0]

    def surface_height_and_gradient(self, point_xy):
        """Return elevation and the XY derivatives of that same bilinear patch."""
        xy = np.asarray(point_xy, dtype=float)[:2]
        fractional = ((xy - self.positions[0]) / self.cell_size).clip(0, self.grid_size - 1)
        lo = fractional.astype(int)
        hi = np.minimum(lo + 1, self.grid_size - 1)
        fx, fy = fractional - lo
        near = (1 - fx) * self.height[lo[0], lo[1]] + fx * self.height[hi[0], lo[1]]
        far = (1 - fx) * self.height[lo[0], hi[1]] + fx * self.height[hi[0], hi[1]]
        dx0 = self.height[hi[0], lo[1]] - self.height[lo[0], lo[1]]
        dx1 = self.height[hi[0], hi[1]] - self.height[lo[0], hi[1]]
        dx = ((1 - fy) * dx0 + fy * dx1) / self.cell_size
        dy = (far - near) / self.cell_size
        gradient = np.where((xy >= self.positions[0]) & (xy <= self.positions[-1]), (dx, dy), 0.)
        return float((1 - fy) * near + fy * far), gradient

    def inside_fill(self, points):
        """Accept one or many world-local positions; B is a 2.9 m square in plan."""
        xy = np.asarray(points, dtype=float)[..., :2]
        return (np.abs(xy - self.fill_center) <= self.box_width / 2).all(axis=-1)

    def _discard_partial_cut(self):
        if self._pending_m3:
            self._pending.fill(0.)
            self._pending_m3 = 0.

    def cut(self, previous_tip_xyz, tip_xyz, bucket_quat_wxyz, free_slots):
        """Emit up to one complete grain per physics tick, from the current lip.

        Slow sub-grain sweeps accumulate locally until a grain detaches. Closing
        the pass before then leaves that soil in place. A released grain debits
        the exact cells that supplied it, including any partial A-zone overlap.
        An exhausted pool leaves the terrain unchanged.
        """
        tip = np.asarray(tip_xyz, dtype=float)
        previous = np.asarray(previous_tip_xyz, dtype=float)
        quat = np.asarray(bucket_quat_wxyz, dtype=float)
        if free_slots <= 0 or not all(np.isfinite(v).all() for v in (tip, previous, quat)):
            self._discard_partial_cut()
            return []

        # The cutting edge follows bucket-local Y. Its horizontal projection
        # gives the swept width; the perpendicular direction is the cutting direction.
        w, qx, qy, qz = quat
        side = np.array([2 * (qx * qy - w * qz), 1 - 2 * (qx**2 + qz**2)])
        length = np.linalg.norm(side)
        if length < 1e-6:
            self._discard_partial_cut()
            return []
        side /= length
        fore = np.array([side[1], -side[0]])
        half_cell = self.cell_size / 2
        ix = np.flatnonzero(np.abs(self.positions - tip[0]) <= .7)
        iy = np.flatnonzero(np.abs(self.positions - tip[1]) <= .7)
        if not (len(ix) and len(iy)):
            self._discard_partial_cut()
            return []
        patch = np.ix_(ix, iy)
        dx = self.positions[ix, None] - tip[0]
        dy = self.positions[None, iy] - tip[1]
        lateral = np.abs(dx * side[0] + dy * side[1])
        axial = np.abs(dx * fore[0] + dy * fore[1])
        footprint = ((.35 + half_cell - lateral) / self.cell_size).clip(0, 1)
        footprint *= ((.12 + half_cell - axial) / self.cell_size).clip(0, 1)
        cell_area = self.cell_size**2
        effective_top = self.height[patch] - self._pending[patch] / cell_area
        penetration = np.maximum(effective_top - max(0., tip[2]), 0.)
        if not np.any(footprint * penetration > 0):
            self._discard_partial_cut()
            return []
        travel = tip - previous
        advance = abs(travel[:2] @ fore) + .15 * abs(travel[:2] @ side) + max(0., -travel[2])
        if advance < 1e-9:
            return []
        proposed = np.minimum(penetration, advance) * footprint * cell_area
        available = proposed.sum()
        remaining = self.grain_volume_m3 - self._pending_m3
        taken = min(available, remaining)
        self._pending[patch] += proposed * (taken / available)
        self._pending_m3 += taken
        if available < remaining:
            return []

        source = float(np.sum(self._pending * self._a_fraction))
        self.height -= self._pending / cell_area
        self.total_cut_m3 += self.grain_volume_m3
        self.cut_m3 += source
        self._discard_partial_cut()
        return [CutGrain(self.grain_volume_m3, source, tuple(map(float, tip)))]
