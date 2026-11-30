"""Single-excavator PhysX test with individually colliding, reusable rigid soil grains."""

import math

import torch
import isaaclab.sim as sim
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg

from .physics import IsaacPivotWorld


class GrainPool:
    """Positions are relative to the environment origin. Active grains are advanced by PhysX."""

    def __init__(self, collection, origin):
        self._collection = collection
        self._origin = origin
        self._parking = collection.data.default_object_state[0, :, :3].clone()
        self.active = torch.zeros(len(self._parking), device=origin.device, dtype=torch.bool)

    @property
    def free_count(self):
        return int((~self.active).sum().item())

    def positions(self):
        return self._collection.data.object_link_pos_w[0] - self._origin

    def velocities(self):
        return self._collection.data.object_com_lin_vel_w[0]

    def _write(self, ids, positions, velocity=None):
        states = self._parking.new_zeros((1, len(ids), 13))
        states[0, :, :3] = positions + self._origin
        states[0, :, 3] = 1.0  # wxyz identity
        if velocity is not None:
            states[0, :, 7:10] = velocity
        self._collection.write_object_state_to_sim(states, object_ids=ids)

    def spawn(self, position, velocity=None):
        """Release one sphere at the supplied point, with zero initial spin."""
        free = torch.nonzero(~self.active, as_tuple=True)[0]
        if free.numel() == 0:
            return None
        slot = free[:1]
        position = torch.as_tensor(position, dtype=self._parking.dtype, device=self.active.device).reshape(1, 3)
        if velocity is not None:
            velocity = torch.as_tensor(velocity, dtype=position.dtype, device=position.device).reshape(1, 3)
        self._write(slot, position, velocity)
        self.active[slot] = True
        return int(slot.item())

    def deactivate(self, ids):
        """Park these slots when their material is explicitly returned to terrain or the test resets."""
        ids = torch.as_tensor(ids, device=self.active.device)
        if ids.dtype == torch.bool:
            if ids.shape != self.active.shape:
                raise ValueError("Expected a mask with one entry per grain")
            ids = ids.nonzero(as_tuple=True)[0]
        else:
            ids = ids.long().flatten()
        if ids.numel():
            self._write(ids, self._parking[ids])
            self.active[ids] = False


class GrainWorld(IsaacPivotWorld):
    def __init__(self, grain_count=32, *, grain_radius=0.1, grain_mass=1.0,
                 device="cuda:0", viewer=False, time_scale=None):
        if not isinstance(grain_count, int) or grain_count < 1:
            raise ValueError("grain_count must be a positive integer")
        if any(not math.isfinite(value) or value <= 0 for value in (grain_radius, grain_mass)):
            raise ValueError("grain_radius and grain_mass must be finite and positive")
        self.grain_count = grain_count
        self.grain_radius = grain_radius
        self.grain_mass = grain_mass
        super().__init__(1, device=device, viewer=viewer, time_scale=time_scale)
        self.grains = GrainPool(self.scene["grains"], self.scene.env_origins[0])
        self.soil_enabled = True
        self.snap = self.snapshot()

    def _make_scene_config(self, path, count, viewer):
        cfg = super()._make_scene_config(path, count, viewer)
        return add_grains(cfg, self.grain_count, self.grain_radius, self.grain_mass, viewer)

    def reset(self, indices=None, yaw_deg=None, joints_deg=None):
        if hasattr(self, "grains") and (indices is None or torch.as_tensor(indices).numel() > 0):
            self.grains.deactivate(self.grains.active)
        return super().reset(indices, yaw_deg, joints_deg)


def add_grains(cfg, grain_count, radius, mass, viewer):
    """Add an independently colliding pool to each replicated machine's scene."""
    side = math.ceil(math.sqrt(grain_count))
    pitch = 2.5 * radius
    storage_z = -4.0
    cfg.storage = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/GrainStorage",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0, 0, storage_z - 0.1)),
        spawn=sim.CuboidCfg(size=(pitch * side + 2 * radius, pitch * side + 2 * radius, 0.2),
                            collision_props=sim.CollisionPropertiesCfg(), visible=False),
    )
    sphere = sim.SphereCfg(
        radius=radius,
        rigid_props=sim.RigidBodyPropertiesCfg(
            # Rolling resistance surrogate for spherical clods on the flat test bed.
            linear_damping=0.05, angular_damping=2.0, max_depenetration_velocity=2.0,
            solver_position_iteration_count=8, solver_velocity_iteration_count=2,
        ),
        mass_props=sim.MassPropertiesCfg(mass=mass),
        collision_props=sim.CollisionPropertiesCfg(contact_offset=min(0.005, 0.1 * radius), rest_offset=0.0),
        physics_material=sim.RigidBodyMaterialCfg(static_friction=0.65, dynamic_friction=0.5, restitution=0.0),
        visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.47, 0.25, 0.10)) if viewer else None,
    )
    bodies = {}
    for index in range(grain_count):
        row, col = divmod(index, side)
        position = ((col - (side - 1) / 2) * pitch, (row - (side - 1) / 2) * pitch, storage_z + radius)
        name = f"SoilGrain_{index:05d}"
        bodies[name] = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/" + name, spawn=sphere,
                                     init_state=RigidObjectCfg.InitialStateCfg(pos=position))
    cfg.grains = RigidObjectCollectionCfg(rigid_objects=bodies)
    return cfg

