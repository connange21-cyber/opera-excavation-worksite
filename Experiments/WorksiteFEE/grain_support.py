"""Unilateral contact between loose PhysX spheres and the uncut elevated raster."""
import torch

from Experiments.IsaacPivot.soil_task_model import CELL_SIZE_M


class GrainMassProperties:
    """Update only the rigid clods in reset lanes, retaining each shape's inertia per kg."""

    def __init__(self, collection):
        self.view = collection.root_physx_view
        self.masses = self.view.get_masses().clone()
        self.inertias = self.view.get_inertias().clone()
        self.inertia_per_kg = self.inertias / self.masses
        body_ids = torch.arange(self.view.count, dtype=torch.int32, device=self.masses.device)
        self.lane_body_ids = collection.reshape_view_to_data(body_ids[:, None]).squeeze(-1)

    def set_lanes(self, lanes, mass_per_grain):
        ids = self.lane_body_ids[torch.as_tensor(lanes, dtype=torch.long, device=self.masses.device)]
        if not ids.numel():
            return
        values = torch.as_tensor(mass_per_grain, device=self.masses.device, dtype=self.masses.dtype)
        values = values[:, None].expand_as(ids).reshape(-1, 1)
        selected = ids.flatten()
        self.masses[selected] = values
        self.inertias[selected] = self.inertia_per_kg[selected] * values
        self.view.set_masses(self.masses, selected)
        self.view.set_inertias(self.inertias, selected)


def height_and_gradient(height, xyz):
    """Current bilinear surface and (dz/dx, dz/dy) at (E,3) or (E,K,3) points."""
    size = height.shape[-1]
    raw = xyz[..., :2] / CELL_SIZE_M + size / 2 - .5
    cell = raw.nan_to_num().clamp(0, size - 1)
    lo = cell.long().clamp_max(size - 2)
    fx, fy = (cell - lo).unbind(-1)
    i, j = lo.unbind(-1)
    lanes = torch.arange(len(height), device=height.device)
    if xyz.ndim == 3:
        lanes = lanes[:, None]
    h00, h10 = height[lanes, i, j], height[lanes, i + 1, j]
    h01, h11 = height[lanes, i, j + 1], height[lanes, i + 1, j + 1]
    level = torch.lerp(torch.lerp(h00, h10, fx), torch.lerp(h01, h11, fx), fy)
    dx = torch.lerp(h10 - h00, h11 - h01, fy) / CELL_SIZE_M
    dy = torch.lerp(h01 - h00, h11 - h10, fx) / CELL_SIZE_M
    gradient = torch.stack((dx, dy), dim=-1)
    return level, torch.where((raw >= 0) & (raw <= size - 1), gradient, 0.)


def surface_contact(height, xyz, radius):
    """Sample the bilinear patch tangent plane and the sphere-to-plane signed distance."""
    level, gradient = height_and_gradient(height, xyz)
    normal = torch.nn.functional.normalize(torch.cat((-gradient, torch.ones_like(level)[..., None]), dim=-1), dim=-1)
    gap = (xyz[..., 2] - level) * normal[..., 2] - radius
    # PhysX already supports the flat roadbed. Pits in the raster do not cut that collider.
    half_width = height.shape[-1] * CELL_SIZE_M / 2
    in_bounds = ((xyz[..., :2] >= -half_width) & (xyz[..., :2] < half_width)).all(-1)
    raised = (level > .001) & in_bounds
    return normal, gap, raised


def contact_wrench(normal, gap, enabled, linear, angular, radius, mass, dt, gravity):
    """Dissipative normal impulse plus bounded sphere/terrain sliding friction, in world axes."""
    vn = (linear * normal).sum(-1)
    # Cancel closing speed and gravity along the normal. Correct overlapping centres
    # gradually, bounded to 0.5 m/s even after a sudden local terrain deposit.
    recover = (-.2 * gap / dt).clamp(0., .5)
    up = (recover - vn + gravity * normal[..., 2] * dt).clamp(0., 4.) * (mass / dt)
    up = torch.where(enabled & (gap <= 0), up, 0.)
    lever = -radius * normal
    slip = linear + torch.linalg.cross(angular, lever, dim=-1)
    slip = slip - (slip * normal).sum(-1, keepdim=True) * normal
    speed = slip.norm(dim=-1)
    # Solid-sphere contact effective tangential mass is 2m/7. Use the loose
    # clod's existing dynamic surface friction (0.5), independent of bulk soil φ.
    friction = torch.minimum((2 / 7) * mass / dt * speed, .5 * up)
    tangent = -slip * (friction / speed.clamp_min(1.e-8))[..., None]
    return torch.nan_to_num(up[..., None] * normal + tangent), torch.nan_to_num(
        torch.linalg.cross(lever, tangent, dim=-1))
