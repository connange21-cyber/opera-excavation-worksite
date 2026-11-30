"""FEE contact and load measurements for the versioned ZX120 articulation."""

import math

import torch

from Experiments.IsaacPivot.observations import _to_local
from .bucket_load import BucketGroundSensor, BucketLoadPanel


def setup_instruments(world):
    """Cache the physical sensor link and constants once. All runtime readings are batched."""
    world.fee_teeth = world.robot.find_bodies("teeth")[0][0]
    world.fee_teeth_mass = world.robot.data.default_mass[:, world.fee_teeth].to(world.device)
    world.fee_gravity = world.tip_local.new_tensor(world.sim.cfg.gravity)
    world.fee_all_envs = torch.arange(world.count, device=world.device, dtype=torch.int32)
    world.fee_body_forces = torch.zeros_like(world.robot.data.body_link_pos_w)
    world.fee_force_positions = torch.zeros_like(world.fee_body_forces)
    world.bucket_ground_sensor = BucketGroundSensor(world)
    world.load_panel = BucketLoadPanel() if world.viewer else None


def apply_blade_force(world, force_w):
    """Write a world-frame wrench at the teeth, preserving its lever arm about the actual COM."""
    world.fee_body_forces[:, world.fee_teeth] = force_w
    world.fee_force_positions[:, world.fee_teeth] = world.snap["tip_position"] + world.scene.env_origins
    world.robot.root_physx_view.apply_forces_and_torques_at_position(
        world.fee_body_forces, None, world.fee_force_positions, world.fee_all_envs, True)


def read_instruments(world):
    """Read solver efforts and the fixed-joint F/T sensor installed between bucket and teeth."""
    from isaaclab.utils.math import quat_apply

    index = world.fee_teeth
    data = world.robot.data
    fixed_wrench_b = data.body_incoming_joint_wrench_b[:, index]
    parent_force_w = quat_apply(data.body_link_quat_w[:, index], fixed_wrench_b[:, :3])
    # Newton's second law on this terminal 0.5 kg teeth link isolates all *external*
    # (soil, native contacts) forces without reading the modeled resistance we applied.
    measured = world.fee_teeth_mass[:, None] * (data.body_com_lin_acc_w[:, index] - world.fee_gravity) - parent_force_w
    torques = world.robot.root_physx_view.get_dof_projected_joint_forces()[:, world.joints]
    native = world.sensor.data.net_forces_w[:, world.shell_contacts[1]]
    teeth_ground, bucket_up = world.bucket_ground_sensor.read(world.dt)
    reading = dict(joint_torque_nm=torques, blade_measured_force_w=measured, blade_native_force_w=native,
                   blade_ground_force_w=teeth_ground, bucket_ground_vertical_n=bucket_up,
                   blade_model_vertical_n=world.fee_body_forces[:, index, 2])
    if world.load_panel is not None:
        world.load_panel.update(world, reading)
    return reading


def state_tail(world, instruments):
    """Seven clipped features: signed boom/arm/bucket/swing moments and teeth load (forward/left/up)."""
    torques = instruments["joint_torque_nm"]
    local = _to_local(world.snap["base_quat"], instruments["blade_measured_force_w"])
    return torch.cat((torques / torques.new_tensor([100000., 25000., 50000., 3200000.]),
                      local / 100000.), dim=1).clamp(-1, 1)


class SoilBladeContact:
    """Elastic horizontal shear mobilization up to FEE passive failure, with separate indentation support."""

    def __init__(self, world, settings):
        self.world, self.settings = world, settings
        self.prev = world.snap["tip_position"].clone()
        self.elastic = torch.zeros_like(self.prev[:, :2])
        self.engaged = torch.zeros_like(self.prev[:, 0], dtype=torch.bool)
        self.force_w = torch.zeros_like(self.prev)
        self.trial_n = torch.zeros_like(self.prev[:, 0])
        self.threshold_n = torch.zeros_like(self.trial_n)
        self.floor_indent = torch.zeros_like(self.trial_n)
        self.actual_sweep = torch.zeros_like(self.trial_n)
        self.unresolved_sweep = torch.zeros_like(self.trial_n)
        if getattr(world, "flat_cut_correction", False) and world.grain_count:
            self.hinges = world.robot.find_bodies(["boom", "arm", "bucket"], preserve_order=True)[0]
        self.cohesion = torch.zeros_like(self.trial_n)
        self.friction = torch.zeros_like(self.trial_n)
        self.density = torch.zeros_like(self.trial_n)
        self.factors = tuple(torch.zeros_like(self.trial_n) for _ in range(3))

    def reset(self, ids, materials):
        from .fee_model import wedge_factors_batch

        ids = torch.as_tensor(ids, device=self.world.device, dtype=torch.long).flatten()
        if ids.numel() != len(materials):
            raise ValueError("Supply exactly one soil per reset lane.")
        for field, attr in ((self.cohesion, "cohesion_pa"), (self.friction, "friction_deg"),
                            (self.density, "density_kg_m3")):
            field[ids] = field.new_tensor([getattr(m, attr) for m in materials])
        for field, values in zip(self.factors, wedge_factors_batch(self.settings, self.friction[ids])):
            field[ids] = values
        self.engaged[ids] = False
        self.prev[ids] = self.world.snap["tip_position"][ids]
        self.elastic[ids] = 0
        self.force_w[ids] = 0
        self.trial_n[ids] = 0
        self.threshold_n[ids] = 0
        self.floor_indent[ids] = 0
        self.actual_sweep[ids] = 0
        self.unresolved_sweep[ids] = 0

    def before_step(self, depth_m, active=None):
        yielded = self.evaluate(depth_m, active)
        apply_blade_force(self.world, self.force_w)
        return yielded

    def _driven_sweep(self, fore, actual, reading, prior_targets):
        """Project the active sagittal hinge command at the tooth and cap it by measured torque."""
        robot = self.world.robot
        pos_w = self.world.snap["tip_position"] + self.world.scene.env_origins
        radii = pos_w[:, None] - robot.data.body_link_pos_w[:, self.hinges]
        # All three joints are authored at their child link origins about local +Y.
        w, x, y, z = robot.data.body_link_quat_w[:, self.hinges].unbind(-1)
        axis = torch.stack((2*(x*y-w*z), 1-2*(x*x+z*z), 2*(y*z+w*x)), -1)
        jac = torch.linalg.cross(axis, radii, dim=-1)
        projected = (jac[:, :, :2] * fore[:, None]).sum(-1)
        cap = math.radians(32) * self.world.dt
        delta = (self.world.targets[:, :3] - prior_targets).clamp(-cap, cap)
        effort = reading["joint_torque_nm"][:, :3]
        sweep = (projected * delta).clamp(-self.floor_indent[:, None], self.floor_indent[:, None])
        noise = .01 * self.world.dt
        usable = ((delta.abs() > 1e-6) & (effort * delta > 0) & (jac[:, :, 2]*delta <= noise)
                  & (sweep.abs() > actual.abs()[:, None])
                  & ((sweep * actual[:, None] >= 0) | (actual.abs()[:, None] < noise)))
        # The discrete joint head commands at most one of these drives per tick.
        index = usable.long().argmax(1, keepdim=True)
        chosen = usable.any(1)
        limit = (effort * projected).abs() / jac.square().sum(-1).clamp_min(.001)
        return (torch.where(chosen, sweep.gather(1, index)[:, 0], actual),
                torch.where(chosen, limit.gather(1, index)[:, 0], torch.inf))

    def evaluate(self, depth_m, active=None, *, surface=None, instruments=None, prior_targets=None):
        """Test the just-measured tip displacement; cache its mobilized force for the next integration."""
        from .fee_model import cutting_force_batch_n, reaction_components

        s = self.settings
        pos = self.world.snap["tip_position"]
        dx = pos - self.prev
        corrected = prior_targets is not None
        if corrected:
            floor_load = instruments["blade_ground_force_w"][:, 2].clamp_min(0.)
            self.floor_indent = (floor_load / s["normal_stiffness_n_m"]).clamp_max(self.world.grain_radius)
            # The rigid roadbed is at z=0 even below an excavated hollow. Only soil
            # that lies above the bounded indentation can contribute to a new cut.
            indent = self.floor_indent[:, None] if depth_m.ndim == 2 else self.floor_indent
            floor_depth = torch.where(indent > 0, (surface + indent).clamp_min(0.), 0.)
            depth_m = torch.maximum(depth_m, floor_depth)
        d = depth_m.mean(1) if depth_m.ndim == 2 else depth_m
        contact = d > 0
        if active is not None:
            contact &= active
        d = torch.where(contact, d, 0.)
        # Only motion perpendicular to the cutting edge mobilizes the passive wedge.
        q = self.world.robot.data.body_link_quat_w[:, self.world.fee_teeth]
        w, x, y, z = q.unbind(1)
        fore = torch.stack((1 - 2*(x*x + z*z), 2*(w*z - x*y)), dim=1)
        fore = torch.nn.functional.normalize(fore, dim=1)
        sweeping = contact & self.engaged
        signed_step = (dx[:, :2] * fore).sum(1)
        if corrected:
            self.actual_sweep = signed_step
            signed_step, drive_limit = self._driven_sweep(fore, signed_step, instruments, prior_targets)
            self.unresolved_sweep = (signed_step.abs() - self.actual_sweep.abs()).clamp_min(0.)
        old_deflection = (self.elastic * fore).sum(1)
        deflection = torch.where(sweeping, old_deflection + signed_step, 0.)
        stiffness = s["tangential_stiffness_n_m"]
        trial = deflection * stiffness
        model_depth = (torch.where(contact[:, None], depth_m, 0.) if depth_m.ndim == 2 else d)
        resultant = cutting_force_batch_n(s, model_depth, self.cohesion, self.friction, self.density, factors=self.factors)
        horizontal, upward = reaction_components(s)
        self.threshold_n = resultant * horizontal
        self.trial_n = trial.abs()
        # Only the plastic (moving) branch releases soil. A held blade may transmit static shear.
        yielding = (sweeping & (self.trial_n > self.threshold_n) & (signed_step*trial > 0)
                    & (signed_step.abs() > 1e-6))
        mobilized = trial.clamp(min=-self.threshold_n, max=self.threshold_n)
        if corrected:
            mobilized = mobilized.clamp(-drive_limit, drive_limit)
            on_floor = self.floor_indent > 0
            yielding &= (~on_floor | ((drive_limit >= self.threshold_n)
                                      & (signed_step.abs() >= .01 * self.world.dt)))
        self.elastic = (mobilized / stiffness)[:, None] * fore
        normal = (s["normal_stiffness_n_m"]*d - s["normal_damping_ns_m"]*dx[:, 2]/self.world.dt
                  ).clamp(0., s["max_indent_force_n"])
        applied = mobilized
        if corrected:
            # Same pair filter as the bearing load; this excludes previously
            # applied model forces and teeth/grain interactions.
            native = instruments["blade_ground_force_w"][:, :2]
            opposing = (-(native*fore).sum(1) * mobilized.sign()).clamp_min(0.)
            applied = torch.where(on_floor, mobilized.sign()*(mobilized.abs()-opposing).clamp_min(0.), mobilized)
        self.force_w[:, :2] = -fore * applied[:, None]
        vertical = normal + mobilized.abs() * (upward/horizontal)
        if corrected:
            vertical = torch.where(on_floor, 0., vertical)
        self.force_w[:, 2] = torch.where(contact, vertical, 0.)
        self.prev.copy_(pos)
        self.engaged = contact
        return yielding
