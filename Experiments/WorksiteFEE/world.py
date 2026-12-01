"""Versioned Isaac worksite: terrain failure, physical clods, and chassis steering."""

import math
import torch

from Experiments.IsaacPivot.asset_model import TOOTH_LATERAL_M, TRACK_HALF_WIDTH_M
from Experiments.IsaacPivot.physics import IsaacPivotWorld, _scene_config
from Experiments.IsaacPivot.grain_world import add_grains
from .fee_model import load_settings, sample_soil
from .rig import SoilBladeContact, apply_blade_force, read_instruments, setup_instruments, state_tail
from .grain_support import GrainMassProperties, height_and_gradient
from .preview_metrics import PreviewMetrics, blade_touches


class FeeWorld(IsaacPivotWorld):
    direct_tracks = True

    def __init__(self, args):
        self.settings = load_settings(args.fee_settings, training_preset=getattr(args, "fee_training_preset", None),
                                      refresh_motion=getattr(args, "fee_refresh_motion", False),
                                      preview_soil=getattr(args, "preview_soil", None))
        self.map_scale = 2 if args.stage == "final" else 1
        if self.map_scale == 2 and self.settings.get("map_scale") != self.map_scale:
            self.settings["map_scale"] = self.map_scale
            self.settings["zone_area_scale"] = self.settings.get("zone_area_scale", 1.) * self.map_scale**2
        if self.map_scale == 2:
            self.settings["zone_min_gap_m"] = 5.
        self.flat_cut_correction = getattr(args, "flat_cut_correction", True)
        for key in ("turn_rate_deg_s", "turn_max_torque_nm", "turn_gain_nm_s"):
            if not math.isfinite(self.settings[key]) or self.settings[key] < 0:
                raise ValueError(f"{key} must be finite and nonnegative.")
        self.swing_rate_rad_s = math.radians(self.settings.get("swing_rate_deg_s", 7.))
        self.turn_rate_rad_s = math.radians(self.settings["turn_rate_deg_s"])
        if self.settings.get("match_track_turn_rate", False):
            self.track_turn_wheel_speed = TRACK_HALF_WIDTH_M * self.turn_rate_rad_s
        self.material_seed = args.seed
        self.next_material_episode = 0
        self.grain_count = args.grains if args.stage in ("scoop", "dump", "final") else 0
        self.grain_radius = .10
        self.grain_volume = 4 * math.pi * self.grain_radius**3 / 3
        self.grain_mass = self.settings["density_kg_m3"] * self.grain_volume
        self.task = None
        super().__init__(args.envs, device=args.device, viewer=args.viewer, time_scale=args.time_scale)
        self.track_turn = torch.zeros_like(self.drive)
        setup_instruments(self)
        self.chassis_index = self.robot.find_bodies("base")[0][0]
        self.turn_moments = torch.zeros_like(self.fee_body_forces)
        self.fee_contact = SoilBladeContact(self, self.settings)
        self.grain_mass_by_lane = self.drive.new_full((self.count, 1), self.grain_mass)
        self.grain_properties = (GrainMassProperties(self.scene["grains"])
                                 if self.grain_count and "unit_weight_kn_m3_range" in self.settings else None)
        self.tooth_offsets = self.tip_local.new_tensor(TOOTH_LATERAL_M)
        self.tail = self.targets.new_zeros((self.count, 7))
        self.peak_torque_nm = torch.zeros_like(self.targets)
        self.peak_blade_n = torch.zeros_like(self.drive)
        self.yield_ticks = torch.zeros_like(self.drive, dtype=torch.long)
        self.materials = [None] * self.count
        self.material_episodes = [-1] * self.count
        self.yielded = torch.zeros_like(self.drive, dtype=torch.bool)
        self.preview_metrics = PreviewMetrics(self.count, self.device) if getattr(args, "preview", None) else None
        if self.preview_metrics is not None and self.grain_count:
            # One teeth link per lane, paired only with the soil clods of that lane.
            ns = self.scene.env_regex_ns.replace(".*", "*")
            grain_paths = [f"{ns}/SoilGrain_{slot:05d}" for slot in range(self.grain_count)]
            # One sphere-box point per tooth shape and grain pair.
            self.preview_grain_contacts = self.sim.physics_sim_view.create_rigid_contact_view(
                ns + "/Excavator/teeth", grain_paths,
                max_contact_data_count=self.count * self.grain_count * len(TOOTH_LATERAL_M))
            if (self.preview_grain_contacts.sensor_count != self.count
                    or self.preview_grain_contacts.filter_count != self.grain_count):
                raise RuntimeError("Could not pair each preview blade with its soil grains.")

    def _make_scene_config(self, path, count, viewer):
        cfg = _scene_config(path, count, viewer, self.map_scale)
        if self.grain_count:
            add_grains(cfg, self.grain_count, self.grain_radius, self.grain_mass, viewer)
        return cfg

    def reset(self, indices=None, yaw_deg=None, joints_deg=None):
        result = super().reset(indices, yaw_deg, joints_deg)
        if hasattr(self, "fee_contact"):
            ids = (torch.arange(self.count, device=self.device) if indices is None
                   else torch.as_tensor(indices, device=self.device).flatten().long())
            materials = []
            for lane in ids.tolist():
                number = self.next_material_episode
                material = sample_soil(self.settings, self.material_seed, number)
                self.material_episodes[lane] = number
                self.materials[lane] = material
                materials.append(material)
                self.next_material_episode += 1
            self.reset_soil_materials(ids, materials)
            self.tail[ids] = 0
            self.yielded[ids] = False
            self.track_turn[ids] = 0
            self.fee_body_forces[ids] = 0
            result["track_turn"] = self.track_turn.clone()
            self.peak_torque_nm[ids] = 0
            self.peak_blade_n[ids] = 0
            self.yield_ticks[ids] = 0
            if self.preview_metrics is not None:
                self.preview_metrics.reset_lanes(ids)
        return result

    def reset_soil_materials(self, ids, materials):
        self.fee_contact.reset(ids, materials)
        if self.grain_properties is not None:
            masses = [m.density_kg_m3 * self.grain_volume for m in materials]
            self.grain_properties.set_lanes(ids, masses)
            self.grain_mass_by_lane[ids, 0] = self.grain_mass_by_lane.new_tensor(masses)

    def step(self, actions, duration=.02):
        # Task substeps already call once per 20 ms; recompute the load before every solve.
        ticks = round(duration / self.dt)
        if ticks < 1 or not math.isclose(ticks*self.dt, duration, abs_tol=1e-6):
            raise ValueError("Expected an integer number of physics ticks.")
        for _ in range(ticks):
            if self.task is not None and self.grain_count:
                force = torch.where(self.task.active[:, None], self.fee_contact.force_w, 0.)
                apply_blade_force(self, force)
                prior_targets = self.targets[:, :3].clone() if self.flat_cut_correction else None
                if self.flat_cut_correction:
                    self.task.soil.apply_surface_support(self.task.active, self.dt)
            super().step(actions, duration=self.dt)
            self.snap["track_turn"] = self.track_turn.clone()
            reading = read_instruments(self)
            self.tail = state_tail(self, reading)
            if self.task is not None:
                valid = self.task.active
                # This is the model contact that supplied the load to the just-completed solve.
                model_contact = self.fee_contact.engaged
                if self.grain_count:
                    tip = self.snap["tip_position"]
                    if self.flat_cut_correction:
                        # Five equal-width strips spanning the blade. On a mound shoulder
                        # the outside tooth can already be buried with the centre in air.
                        w, x, y, z = self.snap["bucket_quat"].unbind(1)
                        side = torch.stack((2*(x*y-w*z), 1-2*(x*x+z*z), 2*(y*z+w*x)), 1)
                        teeth = tip[:, None] + side[:, None] * self.tooth_offsets[:, None]
                    else:
                        teeth = tip
                    surface, gradient = height_and_gradient(self.task.soil.height, teeth)
                    depth = (surface - teeth[..., 2]).clamp_min(0)
                    # SoilTask consumes this gate for exactly the swept edge that just moved.
                    self.yielded = self.fee_contact.evaluate(
                        depth, valid, surface=surface, surface_gradient=gradient,
                        instruments=reading, prior_targets=prior_targets)
                if self.preview_metrics is not None:
                    if self.grain_count:
                        grain_contact = blade_touches(self.preview_grain_contacts, self.dt)
                        # A native floor hit represents soil only where a tooth can still reach
                        # the raster, including the FEE model's bounded flat-ground indentation.
                        surface_top = surface.amax(dim=1) if surface.ndim == 2 else surface
                        floor_is_soil = surface_top >= -self.fee_contact.floor_indent
                        ground_contact = blade_touches(self.bucket_ground_sensor.views["teeth"], self.dt)
                        soil_contact = model_contact | grain_contact | (ground_contact & floor_is_soil)
                    else:
                        # Navigation phases have a rigid test pad and no worksite soil.
                        floor_is_soil = torch.zeros_like(valid)
                        soil_contact = torch.zeros_like(valid)
                    self.preview_metrics.sample_blade(valid, reading, soil_contact, floor_is_soil, self.dt)
                self.peak_torque_nm = torch.maximum(self.peak_torque_nm, torch.where(
                    valid[:, None], reading["joint_torque_nm"].abs(), 0.))
                self.peak_blade_n = torch.maximum(self.peak_blade_n, torch.where(
                    valid, reading["blade_measured_force_w"].norm(dim=1), 0.))
                self.yield_ticks += valid & self.yielded
        return self.snap

    def _control(self, drive, joint, wants_slew):
        super()._control(drive, joint, wants_slew)
        # Wheel skid can stall the surrogate on the rigid roadbed. The new direct-turn
        # command also requests a bounded ground-supported yaw moment, never a pose change.
        s = self.settings
        target = self.track_turn * self.turn_rate_rad_s
        moment = ((target - self.snap["angular_velocity"][:, 2]) * s["turn_gain_nm_s"]
                  ).clamp(-s["turn_max_torque_nm"], s["turn_max_torque_nm"])
        enabled = (self.track_turn != 0) & (self.snap["grounded_count"] >= 2)
        self.turn_moments[:, self.chassis_index, 2] = torch.where(enabled, moment, 0.)
        self.robot.root_physx_view.apply_forces_and_torques_at_position(
            None, self.turn_moments, None, self.fee_all_envs, True)
