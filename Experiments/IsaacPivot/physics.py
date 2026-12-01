"""GPU PhysX through Isaac Lab 2.3.2. Import only after starting AppLauncher."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import torch
import isaaclab.sim as sim
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from .asset_model import (
    DAMPERS,
    FORCE_LIMITS,
    JOINT_NAMES,
    LIMITS_DEG,
    SPRINGS,
    WHEELS,
    WHEEL_RADIUS,
    write_asset,
)


def _scene_config(path, count, viewer, map_scale=1):
    # A single implicit group lets Isaac Lab pass contiguous joint buffers to PhysX.
    patterns = [*JOINT_NAMES, "spring_.*", "spin_.*"]
    drives = {
        "excavator": ImplicitActuatorCfg(
            joint_names_expr=patterns,
            stiffness=dict(zip(patterns, (*SPRINGS, 35000.0, 0.0), strict=True)),
            damping=dict(zip(patterns, (*DAMPERS, 4500.0, 0.0), strict=True)),
            effort_limit_sim=dict(zip(patterns, (*FORCE_LIMITS, 200000.0, 50000.0), strict=True)),
        )
    }
    initial = ArticulationCfg.InitialStateCfg(
        pos=(0, 0, 0.08),
        joint_pos={name: math.radians(v) for name, v in zip(JOINT_NAMES, (-32, 100, 58, 0))},
    )

    @configclass
    class Scene(InteractiveSceneCfg):
        ground = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Ground",
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0, 0, -0.2 * map_scale)),
            spawn=sim.CuboidCfg(
                size=(32 * map_scale, 32 * map_scale, 0.4 * map_scale),
                collision_props=sim.CollisionPropertiesCfg(),
                physics_material=sim.RigidBodyMaterialCfg(static_friction=0.75, dynamic_friction=0.65),
                visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.23, 0.25, 0.21)) if viewer else None,
            ),
        )
        machine = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Excavator",
            spawn=sim.UsdFileCfg(
                usd_path=str(path),
                activate_contact_sensors=True,
                articulation_props=sim.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=False,
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=4,
                ),
            ),
            init_state=initial,
            actuators=drives,
        )
        # With self-collision disabled, all forces on these links come from their own floor.
        contacts = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Excavator/(wheel_.*|rear_shell|teeth|side_shell)",
            update_period=0.0,
        )

    return Scene(num_envs=count, env_spacing=32.0 * map_scale + 4., replicate_physics=True)


class IsaacPivotWorld:
    """Independent free-base excavators. One step advances all environments in physical time."""

    dt = 0.02
    direct_tracks = False
    swing_rate_rad_s = math.radians(7.)
    track_turn_wheel_speed = .6
    _make_scene_config = staticmethod(_scene_config)

    def __init__(self, num_envs, device="cuda:0", *, viewer=False, time_scale=None):
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        if time_scale is not None and not (math.isfinite(time_scale) and time_scale > 0):
            raise ValueError("time_scale must be finite and positive")
        self.count = num_envs
        self.device = torch.device(device)
        self.viewer = viewer
        self.show_footprint = False
        self.soil_enabled = False
        self._soil_view = None
        self._upper_id = None
        self._render_tick = 0
        self.time_scale = time_scale
        self._next_frame_at = 0.0
        self._tick_deadline = 0.0
        # On Windows, Kit may retain a read handle to the referenced USD through application shutdown.
        self._temp = TemporaryDirectory(prefix="isaac_pivot_", ignore_cleanup_errors=True)
        usd = Path(self._temp.name) / "zx120.usda"
        write_asset(usd, viewer=viewer)
        self.sim = sim.SimulationContext(sim.SimulationCfg(dt=self.dt, device=str(device)))
        self.scene = InteractiveScene(self._make_scene_config(usd, num_envs, viewer))
        if self.device.type == "cpu":
            self.scene.filter_collisions()
        if self.viewer:
            self._setup_viewer()
        self.sim.reset()
        if self.viewer and self.time_scale is not None:
            self.sim.set_setting("/app/runLoops/main/rateLimitEnabled", False)
        self.robot = self.scene["machine"]
        if self.robot.is_fixed_base:
            raise RuntimeError("Expected free ZX120 chassis")
        self.sensor = self.scene["contacts"]
        self.joints = self.robot.find_joints(list(JOINT_NAMES), preserve_order=True)[0]
        self.wheel_dofs = self.robot.find_joints(["spin_" + n for n in WHEELS], preserve_order=True)[0]
        self.wheel_contacts = self.sensor.find_bodies(list(WHEELS), preserve_order=True)[0]
        self.shell_contacts = self.sensor.find_bodies(
            ["rear_shell", "teeth", "side_shell"], preserve_order=True
        )[0]
        self.bucket_id = self.robot.find_bodies("bucket")[0][0]
        self.targets = torch.zeros((num_envs, 4), device=self.device)
        self.command = torch.zeros(num_envs, device=self.device)
        self.drive = torch.zeros_like(self.command)
        self.travel_pending = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        # Unity enables the travel/swing interlock for pivot commands only.
        # The move manager may select different experts in different environments.
        self.separate_travel_and_swing = True
        self.slew_pending = torch.zeros_like(self.travel_pending)
        self.release = torch.zeros_like(self.travel_pending)
        self._park_mode = torch.zeros_like(self.travel_pending)
        self._slew_mode = torch.zeros_like(self.travel_pending)
        self.limits = torch.deg2rad(torch.tensor(LIMITS_DEG, device=self.device, dtype=torch.float32))
        self.tip_local = torch.tensor((1.2300036, 0.0, 0.0), device=self.device).expand(num_envs, 3)
        self.front_mount = torch.tensor((1.5, 0, 0.3), device=self.device).expand(num_envs, 3)
        self.up = torch.zeros_like(self.tip_local)
        self.up[:, 2] = 1
        self.snap = self.reset()

    def _setup_viewer(self):
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

        light = sim.DomeLightCfg(intensity=850.0, color=(1.0, 0.97, 0.92))
        light.func("/World/PivotSky", light)
        goal = sim.CylinderCfg(
            radius=0.50, height=0.06,
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.12, 0.85, 0.16)),
        )
        footprint = sim.CuboidCfg(size=(2.9, 2.9, 0.02),
                                  visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.12, 0.62, 0.16)))
        self._goal_markers = VisualizationMarkers(
            VisualizationMarkersCfg(prim_path="/Visuals/PivotGoals", markers={"goal": goal, "footprint": footprint})
        )
        self._goal_markers.set_visibility(False)

    def show_goals(self, local_goals, env_ids=None, *, reframe=True):
        if env_ids is None:
            env_ids = slice(len(local_goals))
        positions = self.scene.env_origins[env_ids] + local_goals
        positions[:, 2] += 0.04
        self._goal_markers.set_visibility(True)
        self._goal_markers.visualize(translations=positions, marker_indices=[int(self.show_footprint)] * len(positions))
        # Only reframe when the excavator the camera follows starts a new episode.
        if not reframe:
            return
        chassis = self.robot.data.root_link_pos_w[0]
        rotation = self.robot.data.root_link_quat_w[:1]
        eye = chassis + quat_apply(rotation, chassis.new_tensor([[5, -14, 6]]))[0]
        target = chassis + quat_apply(rotation, chassis.new_tensor([[2, 0, 1.4]]))[0]
        self.sim.set_camera_view(eye=eye.tolist(), target=target.tolist())

    def show_soil(self, soil, cut, fill, *, reframe=True):
        """Show the live soil, A and B of the excavator followed by the camera."""
        if not self.viewer:
            return
        if self._soil_view is None:
            from .soil_view import WorksiteSoilView
            self._soil_view = WorksiteSoilView(self, soil)
        elif self._soil_view.soil is not soil:
            self._soil_view.soil = soil
        elif not reframe:
            return  # A different parallel environment restarted.
        self._soil_view.set_goals(cut[0], fill[0])
        self._soil_view.update(self.snap)
        if reframe:
            origin = self.scene.env_origins[0]
            chassis = self.robot.data.root_link_pos_w[0]
            goals = torch.stack((cut[0], fill[0])) + origin
            center = (chassis + goals.sum(dim=0)) / 3
            center[2] = origin[2] + 0.7
            # Look from the goals' side so the chassis does not hide the pit.
            directions = torch.nn.functional.normalize(goals[:, :2] - chassis[:2], dim=1)
            view = directions.sum(dim=0)
            if view.norm().item() < .001:
                view = torch.stack((-directions[0, 1], directions[0, 0]))
            eye = center.clone()
            eye[:2] += 13 * view / view.norm()
            eye[2] += 10
            self.sim.set_camera_view(eye=eye.tolist(), target=center.tolist())

    def reset(self, indices=None, yaw_deg=None, joints_deg=None):
        ids = (
            torch.arange(self.count, device=self.device)
            if indices is None
            else torch.as_tensor(indices, device=self.device, dtype=torch.long).flatten()
        )
        pose = self.robot.data.default_root_state[ids].clone()
        pose[:, :3] += self.scene.env_origins[ids]
        if yaw_deg is not None:
            # Unity's positive chassis yaw rotates right. Positive ROS/Isaac yaw rotates left.
            half = torch.as_tensor(yaw_deg, device=self.device) * (-math.pi / 360.0)
            pose[:, 3] = torch.cos(half)
            pose[:, 6] = torch.sin(half)
        q = self.robot.data.default_joint_pos[ids].clone()
        if joints_deg is not None:
            q[:, self.joints] = torch.deg2rad(
                torch.as_tensor(joints_deg, dtype=q.dtype, device=self.device)
            )
        self.robot.write_root_link_state_to_sim(pose, env_ids=ids)
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)
        self.robot.set_joint_position_target(q, env_ids=ids)
        self.robot.set_joint_velocity_target(torch.zeros_like(q), env_ids=ids)
        self.robot.set_joint_effort_target(torch.zeros_like(q), env_ids=ids)
        self.scene.reset(ids)
        self.sim.forward()
        self.targets[ids] = q[:, self.joints]
        for field in (self.command, self.drive, self.travel_pending, self.slew_pending, self.release):
            field[ids] = 0
        self.snap = self.snapshot()
        # Contact reports are generated on physics ticks. Never reuse the previous episode's reports.
        for key in (
            "track_load_n",
            "rear_load_n",
            "grounded_count",
            "bucket_grounded",
            "rear_grounded",
            "teeth_grounded",
            "rear_supported",
            "front_raised",
        ):
            self.snap[key][ids] = 0
        return self.snap

    def step(self, actions, duration=0.2):
        n = round(duration / self.dt)
        if n < 1 or not math.isclose(n * self.dt, duration, abs_tol=1.0e-6):
            raise ValueError("Step duration must be a positive multiple of 0.02 s")
        actions = torch.as_tensor(actions, device=self.device, dtype=torch.long)
        if actions.shape != (self.count,):
            raise ValueError(f"Expected actions of shape ({self.count},)")
        # Actions are validated once by the policy contract; keep the inner control loop on the GPU.
        requested_drive = actions // 9
        requested_joint = actions % 9
        if self.direct_tracks:
            spin = actions >= 27
            requested_drive = torch.where(spin, actions - 24, requested_drive)
            requested_joint = torch.where(spin, 0, requested_joint)
        wants_slew = requested_joint >= 7
        requested_drive = torch.where(wants_slew & self.separate_travel_and_swing, 0, requested_drive)
        for _ in range(n):
            if self.time_scale is not None and self._tick_deadline == 0.0:
                self._tick_deadline = perf_counter()
            self._control(requested_drive, requested_joint, wants_slew)
            self.scene.write_data_to_sim()
            render_with_step = False
            if self.viewer:
                if not self.sim.app.is_running():
                    raise KeyboardInterrupt("Isaac Sim was closed.")
                if self.time_scale is None:
                    self._render_tick += 1
                    render_with_step = self._render_tick % 2 == 0
                    if render_with_step and self._soil_view is not None:
                        self._soil_view.update(self.snap)
            self.sim.step(render=render_with_step)
            self.scene.update(self.dt)
            self.snap = self.snapshot()
            if self.time_scale is not None:
                if self.viewer and perf_counter() >= self._next_frame_at:
                    self._next_frame_at = perf_counter() + 0.1
                    # Lab render flushes the completed physics pose to the viewport
                    # with physics paused for this graphics update.
                    if self._soil_view is not None:
                        self._soil_view.update(self.snap)
                    self.sim.render()
                # A wall-time target only. Advance PhysX exactly once per 0.02 s
                # of simulated time even if the requested playback speed is high.
                self._tick_deadline += self.dt / self.time_scale
                now = perf_counter()
                if self._tick_deadline > now:
                    sleep(self._tick_deadline - now)
                else:
                    self._tick_deadline = now
        return self.snap

    def _control(self, drive, joint, wants_slew):
        q, v = self.snap["joint_position"], self.snap["joint_velocity"]
        moving = self.snap["linear_velocity"][:, :2].norm(dim=1) > 0.1
        if self.direct_tracks:
            moving |= self.snap["angular_velocity"][:, 2].abs() > math.radians(3)
        self.travel_pending &= (drive != 0) | moving
        self.slew_pending &= wants_slew | (v[:, 3].abs() > math.radians(1))
        separate = self.separate_travel_and_swing
        applied_drive = torch.where(self.slew_pending & separate, 0, drive)
        joint = torch.where(self.travel_pending & wants_slew & separate, 0, joint)
        self.travel_pending |= applied_drive != 0
        self.slew_pending |= joint >= 7
        self.drive = (applied_drive == 1).float() - (applied_drive == 2).float()
        target_joints = self.targets[:, :3]
        for i in range(3):
            direction = (joint == 2 * i + 2).float() - (joint == 2 * i + 1).float()
            start = target_joints[:, i]
            if i == 0:
                start = torch.where(direction * (start - q[:, i]) < 0, q[:, i], start)
            target_joints[:, i] = torch.clamp(
                start + direction * math.radians(32) * self.dt, self.limits[i, 0], self.limits[i, 1]
            )
        slew = (joint == 8).float() - (joint == 7).float()
        self.targets[:, 3] = torch.where((slew == 0) & (self.command != 0), q[:, 3], self.targets[:, 3])
        self.release = (
            ~(self.travel_pending & separate)
            & self.snap["rear_supported"]
            & ((slew != 0) | (self.release & (v[:, 3].abs() > math.radians(1))))
        )
        self.command = slew
        # Change PhysX drive properties only when a lane switches mode; parameter writes use CPU
        # buffers in Isaac Lab 2.3.2. Contact forces, commands and observations stay on-device.
        moving_slew = slew != 0
        if not torch.equal(moving_slew, self._slew_mode):
            k = (~moving_slew).float()[:, None] * SPRINGS[3]
            self.robot.write_joint_stiffness_to_sim(k, joint_ids=self.joints[3:4])
            self._slew_mode = moving_slew
        parked = (applied_drive == 0) & ~self.release
        if not torch.equal(parked, self._park_mode):
            c = (parked.float()[:, None] * 50000.0).expand(-1, 6)
            self.robot.write_joint_damping_to_sim(c, joint_ids=self.wheel_dofs)
            self._park_mode = parked
        cmd_v = torch.zeros_like(self.targets)
        cmd_v[:, 3] = slew * self.swing_rate_rad_s
        self.robot.set_joint_position_target(self.targets, joint_ids=self.joints)
        self.robot.set_joint_velocity_target(cmd_v, joint_ids=self.joints)
        wheel_v = self.robot.data.joint_vel[:, self.wheel_dofs]
        # Unity's P controller uses the measured middle wheel on each side (m/s).
        middle = wheel_v[:, 2:4].repeat(1, 3) * WHEEL_RADIUS
        traction = ((0.6 * self.drive[:, None] - middle) * 500).clamp(-5000, 5000)
        if self.direct_tracks:
            self.track_turn = (applied_drive == 3).float() - (applied_drive == 4).float()
            # Positive yaw in Isaac turns left. Left wheels reverse, right wheels advance.
            signs = middle.new_tensor([-1., 1., -1., 1., -1., 1.])
            target = self.track_turn_wheel_speed * self.track_turn[:, None] * signs
            spin_effort = ((target - middle) * 8000).clamp(-5000, 5000)
            traction = torch.where(self.track_turn[:, None] != 0, spin_effort, traction)
        # A stopped wheel's velocity target is zero. Its native implicit drive supplies the
        # braking reaction up to the prefab's 50,000 Nm cap, or freewheels under rear-supported slew.
        effort = torch.where((applied_drive != 0)[:, None], traction, 0.0)
        self.robot.set_joint_effort_target(effort, joint_ids=self.wheel_dofs)

    def snapshot(self):
        data = self.robot.data
        origin = self.scene.env_origins
        base = data.root_link_pos_w - origin
        base_quat = data.root_link_quat_w
        bucket_q = data.body_link_quat_w[:, self.bucket_id]
        bucket = data.body_link_pos_w[:, self.bucket_id]
        tip = bucket + quat_apply(bucket_q, self.tip_local) - origin
        loads = self.sensor.data.net_forces_w[:, :, 2].clamp(min=0)
        wheels = loads[:, self.wheel_contacts]
        rear_load, teeth_load, other_load = loads[:, self.shell_contacts].unbind(1)
        supported = wheels > 0.05
        bucket_up = quat_apply_inverse(bucket_q, self.up)
        rear = (rear_load > 0.05) & (-bucket_up[:, 2] >= 0.35) & (bucket_up[:, 1].abs() <= 0.7)
        teeth = teeth_load > 0.05
        back_only = rear & ~teeth & (other_load <= 0.05)
        # Wheel clearance in Unity uses the chassis-mounted wheel transforms, not its suspension travel.
        front_height = base[:, 2] + quat_apply(base_quat, self.front_mount)[:, 2]
        front_clear = front_height - WHEEL_RADIUS
        roll = torch.rad2deg(quat_apply_inverse(base_quat, self.up)[:, 1].abs().clamp(0, 1).asin())
        snapshot = {
            "base_position": base,
            "base_quat": base_quat,
            "linear_velocity": data.root_com_lin_vel_w,
            "angular_velocity": data.root_com_ang_vel_w,
            "tip_position": tip,
            "joint_position": data.joint_pos[:, self.joints],
            "joint_velocity": data.joint_vel[:, self.joints],
            "joint_target": self.targets.clone(),
            "swing_command": self.command.clone(),
            "drive": self.drive.clone(),
            "grounded_count": supported.sum(1),
            "front_raised": ~supported[:, 4:].any(1) & supported[:, :2].all(1),
            "front_clearance": front_clear,
            "front_track_height": front_height,
            "side_tilt_deg": roll,
            "bucket_grounded": (rear_load + teeth_load + other_load) > 0.05,
            "rear_grounded": rear,
            "teeth_grounded": teeth,
            "rear_supported": back_only,
            "rear_load_n": rear_load,
            "track_load_n": wheels,
        }
        if self.soil_enabled:
            if self._upper_id is None:
                self._upper_id = self.robot.find_bodies("upper")[0][0]
            snapshot.update(bucket_quat=bucket_q, bucket_position=bucket - origin,
                            swing_position=data.body_link_pos_w[:, self._upper_id] - origin)
        return snapshot

    def close(self):
        # Unsubscribe Isaac Lab's interactive timeline STOP handler before Kit closes the stage.
        # Firing STOP first can wait indefinitely for a headless user to press Play.
        self.sim.clear_all_callbacks()
        self.sim.clear_instance()
        self._temp.cleanup()
