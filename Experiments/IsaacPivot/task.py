"""Worksite pivot phases on flat ground. Positions are environment-local, in metres."""

import math
import torch

from .observations import delta_angle, heading, observe

PHYSICS_DT = 0.02
DECIMATION = 10
DECISION_DT = PHYSICS_DT * DECIMATION
SIMPLE_TURN_TOLERANCE_DEG = 0.5
SIMPLE_TURN_STOP_SECONDS = 2.0
SIMPLE_TURN_STOP_SPEED = 0.10
SIMPLE_TURN_STOP_YAW_RATE_DEG = 3.0
SIMPLE_TURN_SUCCESS_REWARD = 1.0
SIMPLE_TURN_TEETH_COST_PER_SECOND = 0.1
FEE_HEADING_TOLERANCE_DEG = 0.5
FEE_HEADING_HOLD_SECONDS = 2.0
# Match the original 30 brake ticks before capturing the initial pose.
SETTLE_DECISIONS = 3
SENSORS = (
    "base_position",
    "base_quat",
    "linear_velocity",
    "angular_velocity",
    "tip_position",
    "joint_position",
    "joint_velocity",
    "joint_target",
    "swing_command",
    "drive",
    "grounded_count",
    "bucket_grounded",
    "front_raised",
    "front_clearance",
)


class PivotTask:
    """Independent episodes sharing a single vectorized physics clock."""

    decision_dt = DECISION_DT
    heading_align = False

    def __init__(self, world, num_envs, device, seconds, goal, seed, phase=2, simple_turn_test=False):
        if phase not in (1, 2, 3):
            raise ValueError("Expected pivot phase 1, 2 or 3")
        if simple_turn_test and phase != 2:
            raise ValueError("simple_turn_test is available only for pivot 2-2")
        self.world, self.n, self.device = world, num_envs, device
        self.phase = phase
        self.simple_turn_test = simple_turn_test
        self.success_reason = ("rear_contact", "turned_to_target", "aligned_landed")[phase - 1]
        self.seconds, self.goal = seconds, goal
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.brake = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.settling = torch.zeros_like(self.brake)
        self.active = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.had_rear = torch.zeros_like(self.active)
        self.previous_support = torch.zeros_like(self.active)
        self.success = torch.zeros_like(self.active)
        self.unstable = torch.zeros_like(self.active)
        self.start = torch.zeros((num_envs, 3), device=device)
        self.cut = torch.zeros_like(self.start)
        self.target = torch.zeros_like(self.start)
        self.time = torch.zeros(num_envs, device=device)
        self.reward_sum = torch.zeros_like(self.time)
        self.teeth_contact_seconds = torch.zeros_like(self.time)
        self.turn_stop_seconds = torch.zeros_like(self.time)
        self.hold = torch.zeros_like(self.time)
        self.turn = torch.zeros_like(self.time)
        self.error = torch.zeros_like(self.time)
        self.initial = torch.zeros_like(self.time)
        self.start_yaw = torch.zeros_like(self.time)
        self.cached_heading = torch.zeros_like(self.time)
        self.goal_yaw = torch.zeros_like(self.time)

    def draw(self, low, high, count=None):
        if count is None:
            count = self.n
        return torch.rand(count, generator=self.generator, device=self.device) * (high - low) + low

    def reset(self, count):
        """Initial reset, when no other episode needs to keep advancing."""
        self.active.zero_()
        self.settling.zero_()
        ids = torch.arange(count, device=self.device)
        self._spawn(ids)
        for _ in range(SETTLE_DECISIONS * DECIMATION):
            self.s = self.world.step(self.brake, duration=PHYSICS_DT)
        self._start_settled(ids)
        return self.observation()

    def reset_lanes(self, ids):
        """Launch replacement episodes; other lanes keep their current state and physics time."""
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long).flatten()
        if ids.numel():
            self._spawn(ids)
        return self.observation()

    def _spawn_parameters(self, ids):
        count = ids.numel()
        yaw = self.draw(0, 360, count)
        boom = self.draw(-36, -28, count)
        arm = self.draw(96, 104, count)
        bucket = self.draw(54, 61, count)
        joints = torch.stack((boom, arm, bucket, torch.zeros_like(yaw)), dim=1)
        if self.phase == 1 and not self.heading_align:
            native_offset = self.draw(-180, 180, count)
        else:
            native_offset = torch.where(self.draw(0, 1, count) < 0.5, -1, 1) * self.draw(12, 180, count)
        radius = self.draw(5, 8, count)
        return yaw, joints, native_offset, radius

    def _spawn(self, ids):
        yaw, joints, native_offset, radius = self._spawn_parameters(ids)
        native_yaw = torch.deg2rad(yaw + native_offset)
        # DigFillTrainingMap places A relative to the map origin, before settling.
        self.cut[ids] = torch.stack(
            (radius * native_yaw.cos(), -radius * native_yaw.sin(), torch.zeros_like(yaw)), dim=1
        )
        self.s = self.world.reset(indices=ids, yaw_deg=yaw, joints_deg=joints)
        self.active[ids] = False
        self.settling[ids] = SETTLE_DECISIONS
        self.time[ids] = 0
        self.reward_sum[ids] = 0
        self.teeth_contact_seconds[ids] = 0
        self.turn_stop_seconds[ids] = 0
        self.turn[ids] = 0
        self.hold[ids] = 0
        self.had_rear[ids] = False
        self.previous_support[ids] = False
        self.success[ids] = False
        self.unstable[ids] = False

    def _start_settled(self, ids):
        start = self.s["base_position"][ids]
        yaw = heading(self.s["base_quat"][ids])
        self.start[ids] = start
        self.start_yaw[ids] = yaw
        self.cached_heading[ids] = yaw
        offset = (self.cut[ids] - start)[:, :2]
        native = delta_angle(torch.atan2(-offset[:, 1], offset[:, 0]) - yaw)
        error_deg = torch.rad2deg(native)
        adjustable_goal = self.heading_align or self.phase != 1
        if adjustable_goal and self.goal in ("near", "medium"):
            limit = 30 if self.goal == "near" else 65
            magnitude = 12 + (limit - 12) * ((error_deg.abs() - 12) / 168).clamp(0, 1)
            error_deg = torch.where(error_deg < 0, -magnitude, magnitude)
        elif adjustable_goal and self.goal not in ("native", "unity"):
            error_deg = torch.full_like(yaw, float(self.goal))
        self.initial[ids] = error_deg
        goal_yaw = yaw + torch.deg2rad(error_deg)
        self.goal_yaw[ids] = goal_yaw
        if self.heading_align and self.goal in ("unity", "native"):
            self.target[ids] = self.cut[ids]
        else:
            distance = torch.linalg.vector_norm(offset, dim=1)
            self.target[ids, 0] = start[:, 0] + distance * goal_yaw.cos()
            self.target[ids, 1] = start[:, 1] - distance * goal_yaw.sin()
            self.target[ids, 2] = 0
        self.error[ids] = error_deg.abs()
        self.settling[ids] = 0
        self.active[ids] = True
        if getattr(self.world, "viewer", False):
            visible = self.active.nonzero().flatten()
            self.world.show_goals(self.target[visible], visible, reframe=bool((ids == 0).any().item()))

    def observation(self):
        return observe(
            **{key: self.s[key] for key in SENSORS},
            goal_position=self.target,
            cut_center=self.cut,
            start_position=self.start,
            start_heading=self.start_yaw,
            goal_heading=self.goal_yaw,
            elapsed=self.time,
            episode_seconds=self.seconds,
            rear_turn=torch.deg2rad(self.turn),
            hold_seconds=self.hold,
            pivot_heading=self.cached_heading
        )

    def _tick_landing_observation(self, s, turned, good):
        landed = ((s["grounded_count"] == 6) & ~s["bucket_grounded"].bool() &
                  (s["linear_velocity"].norm(dim=1) <= 0.15) &
                  (s["angular_velocity"][:, 2].abs() <= math.radians(2)) &
                  ((s["base_position"][:, :2] - self.start[:, :2]).square().sum(dim=1) <= 1))
        self.hold = torch.where(good, torch.where(turned & landed, self.hold + PHYSICS_DT, 0.0), self.hold)

    def step(self, actions):
        start_active = self.active.clone()
        total = torch.zeros_like(self.turn)
        for _ in range(DECIMATION):
            self.cached_heading = heading(self.s["base_quat"])
            self.s = self.world.step(torch.where(self.active, actions, self.brake), duration=PHYSICS_DT)
            s = self.s
            self.time += self.active * PHYSICS_DT
            xyz, quat = s["base_position"], s["base_quat"]
            up_z = 1 - 2 * (quat[:, 1].square() + quat[:, 2].square())
            physical_failure = (~torch.isfinite(xyz).all(dim=1) | ~torch.isfinite(quat).all(dim=1) |
                                (xyz[:, :2].abs().amax(dim=1) > 14) | (xyz[:, 2] < -1) | (up_z < 0.60))
            good = self.active & ~physical_failure
            error = torch.rad2deg(delta_angle(self.goal_yaw - heading(quat))).abs()
            support = s["rear_supported"].bool()
            teeth = s["teeth_grounded"].bool()
            rear = s["rear_grounded"].bool() & ~teeth
            eligible = support & self.previous_support
            if getattr(self.world, "direct_tracks", False):
                eligible |= self.world.track_turn != 0
            # The supported-turn observation has a fixed reference even when the FEE reward
            # follows the marker as the chassis translates.
            previous_error = (torch.rad2deg(delta_angle(self.goal_yaw - self.cached_heading)).abs()
                              if self.heading_align else self.error)
            reduction = previous_error - error
            credit = torch.where(eligible, reduction, reduction.clamp_max(0))
            turn = torch.minimum(
                (self.turn + credit).clamp_min(0), (self.initial.abs() - error).clamp_min(0)
            )
            if self.heading_align:
                # Slot 22 still describes landed hold time for Unity policy compatibility.
                turned = (error <= 5) & (turn > 0) & (turn + 5.0001 >= self.initial.abs())
                self._tick_landing_observation(s, turned, good)
                error, succeeded, gain = self._heading_progress_reward(good)
                total += gain
            elif self.simple_turn_test:
                stopped = ((s["drive"] == 0) & (s.get("track_turn", 0) == 0) &
                           (s["linear_velocity"][:, :2].norm(dim=1) <= SIMPLE_TURN_STOP_SPEED) &
                           (s["angular_velocity"][:, 2].abs() <= math.radians(SIMPLE_TURN_STOP_YAW_RATE_DEG)))
                aligned = error <= SIMPLE_TURN_TOLERANCE_DEG + 1e-5
                # Freeze the terminal measurement while inactive lanes await their reset.
                self.turn_stop_seconds = torch.where(
                    self.active, torch.where(good & aligned & stopped, self.turn_stop_seconds + PHYSICS_DT, 0.0),
                    self.turn_stop_seconds
                )
                succeeded = self.turn_stop_seconds + 1e-5 >= SIMPLE_TURN_STOP_SECONDS
                tooth_seconds = (self.active & teeth).float() * PHYSICS_DT
                self.teeth_contact_seconds += tooth_seconds
                total += (good & succeeded).float() * SIMPLE_TURN_SUCCESS_REWARD
                total -= tooth_seconds * SIMPLE_TURN_TEETH_COST_PER_SECOND
            else:
                turned = (error <= 5) & (turn > 0) & (turn + 5.0001 >= self.initial.abs())
                first_contact = (rear & ~self.had_rear).float()
                if self.phase == 1:
                    gain, succeeded = first_contact, rear
                elif self.phase == 2:
                    succeeded = turned
                    if self.goal == "unity":
                        gain = first_contact + (turn - self.turn) / self.initial.abs().clamp_min(5)
                    else:
                        gain = 0.05 * (first_contact + turn - self.turn) + turned.float()
                else:
                    self._tick_landing_observation(s, turned, good)
                    succeeded = self.hold + 0.0001 >= 0.5
                    gain = (turn - self.turn) / self.initial.abs().clamp_min(5) + succeeded.float()
                tilt = ((s["side_tilt_deg"].abs() - 10) / 20).clamp(0, 1)
                total += torch.where(good, gain, 0.0) - torch.where(self.active, tilt * PHYSICS_DT, 0.0)
            self.had_rear |= good & rear
            self.previous_support = good & support
            self.error = torch.where(good, error, self.error)
            self.turn = torch.where(good, turn, self.turn)
            self.unstable |= self.active & physical_failure
            self.success |= good & succeeded
            self.active = good & ~succeeded & (self.time + 0.0001 < self.seconds)
        self.reward_sum += total
        done = start_active & ~self.active
        # Each respawn brakes on the shared clock. Its first policy action comes
        # on the decision after its own 30th settling tick.
        ready = (self.settling == 1).nonzero().flatten()
        self.settling = (self.settling - 1).clamp_min_(0)
        if ready.numel():
            self._start_settled(ready)
        # Time is observed and ends the finite-horizon Unity task, including timeout.
        return self.observation(), total, done
