"""Worksite 1-1/1-2 driving and the physical environment of the 3-1 option manager."""

import math

import torch

from .observations import delta_angle, heading, observe
from .soil_task_model import BOX_WIDTH
from .task import DECIMATION, DECISION_DT, PHYSICS_DT, SENSORS, PivotTask


def footprint_distance(position, center, width=BOX_WIDTH):
    """Horizontal distance to the edge of an axis-aligned square."""
    outside = ((position[:, :2] - center[:, :2]).abs() - width / 2).clamp_min(0)
    return torch.linalg.vector_norm(outside, dim=1)


class DriveTask(PivotTask):
    decision_dt = DECISION_DT

    def __init__(self, world, num_envs, device, seconds, goal, seed, phase=1, *, move=False):
        if phase not in (1, 2) or (move and phase != 1):
            raise ValueError("Drive supports phases 1 and 2; move supports phase 1.")
        super().__init__(world, num_envs, device, seconds, "native", seed)
        self.move = move
        self.phase = phase
        self.approach_only = not move and phase == 1
        if phase == 2:
            self.parking_offset = torch.zeros_like(self.time)
        self.success_reason = "approached" if self.approach_only else "parked"
        self.world.separate_travel_and_swing = False
        self.initial_distance = torch.zeros_like(self.time)
        self.distance = torch.zeros_like(self.time)
        self.tip_distance = torch.zeros_like(self.time)
        self.parked_time = torch.zeros_like(self.time)
        # Unity resets this reference when the move manager switches to the pivot expert.
        self.pivot_time = torch.zeros_like(self.time)
        self.pivot_error = torch.zeros_like(self.time)
        self.pivot_offset = torch.zeros_like(self.time)
        self.pivot_hold = torch.zeros_like(self.time)

    def _spawn_parameters(self, ids):
        count = ids.numel()
        yaw = self.draw(0, 360, count)
        straight_bearing = (self.draw(0, 1, count) >= 0.5).float() * 180
        if self.move:
            bearing = self.draw(-180, 180, count)
            bearing = torch.where(self.draw(0, 1, count) < 0.25, straight_bearing, bearing)
            radius = self.draw(4, 9, count)
            joints = torch.stack((self.draw(-36, -28, count), self.draw(96, 104, count),
                                  self.draw(54, 61, count), torch.zeros_like(yaw)), dim=1)
        else:
            bearing = straight_bearing
            radius = self.draw(5, 8, count)
            if self.phase == 2:
                self.parking_offset[ids] = torch.where(bearing == 0, radius, -radius)
            joints = yaw.new_tensor([-46, 114, 46, 0]).expand(count, -1)
        return yaw, joints, bearing, radius

    def _reset_reference(self, ids):
        position = self.s["base_position"][ids]
        yaw = heading(self.s["base_quat"][ids])
        delta = self.target[ids, :2] - position[:, :2]
        bearing = torch.atan2(-delta[:, 1], delta[:, 0])
        # ExcavationWorksite.GoalYaw uses the current heading within 20 cm of the marker.
        goal_yaw = torch.where(delta.norm(dim=1) > 0.2, bearing, yaw)
        offset = torch.rad2deg(delta_angle(goal_yaw - yaw))
        self.start[ids] = position
        self.start_yaw[ids] = yaw
        self.cached_heading[ids] = yaw
        self.goal_yaw[ids] = goal_yaw
        self.pivot_offset[ids] = offset
        self.pivot_error[ids] = offset.abs()
        self.pivot_time[ids] = 0
        self.pivot_hold[ids] = 0
        self.turn[ids] = 0
        self.previous_support[ids] = False

    def begin_pivot_option(self, ids):
        """Reset only the selected experts' reference frame while preserving the live worksite."""
        self._reset_reference(ids)
        return self.observation()

    def _start_settled(self, ids):
        if self.phase == 2:
            # Use the heading of the settled tracks for the first drive decision, including lane restarts.
            yaw = heading(self.s["base_quat"][ids])
            forward = torch.stack((yaw.cos(), -yaw.sin()), dim=1)
            self.cut[ids, :2] = self.s["base_position"][ids, :2] + self.parking_offset[ids, None] * forward
        self.target[ids] = self.cut[ids]
        self._reset_reference(ids)
        self.initial[ids] = self.pivot_offset[ids]
        self.error[ids] = self.initial[ids].abs()
        self.initial_distance[ids] = footprint_distance(self.s["base_position"][ids], self.cut[ids])
        self.distance[ids] = self.initial_distance[ids]
        self.tip_distance[ids] = footprint_distance(self.s["tip_position"][ids], self.cut[ids])
        self.parked_time[ids] = 0
        self.settling[ids] = 0
        self.active[ids] = True
        if getattr(self.world, "viewer", False):
            visible = self.active.nonzero().flatten()
            self.world.show_goals(self.target[visible], visible, reframe=bool((ids == 0).any().item()))

    def observation(self, *, cut_width=BOX_WIDTH):
        obs = observe(
            **{key: self.s[key] for key in SENSORS}, goal_position=self.target, cut_center=self.cut,
            start_position=self.start, start_heading=self.start_yaw, goal_heading=self.goal_yaw,
            elapsed=self.time, episode_seconds=self.seconds, rear_turn=torch.deg2rad(self.turn),
            hold_seconds=self.pivot_hold, pivot_heading=self.cached_heading, cut_width=cut_width,
        )
        obs[:, 20] = (self.pivot_time / 35).clamp(0, 1)
        return obs

    def _tick_pivot_observations(self):
        # WorksitePivotObservations.Tick in Unity runs before the next physics integration.
        s = self.s
        self.cached_heading = heading(s["base_quat"])
        error = torch.rad2deg(delta_angle(self.goal_yaw - self.cached_heading)).abs()
        support = s["rear_supported"].bool()
        reduction = self.pivot_error - error
        turning = (support & self.previous_support) | (s.get("track_turn", 0) != 0)
        reduction = torch.where(turning, reduction, reduction.clamp_max(0))
        turn = torch.minimum((self.turn + reduction).clamp_min(0), (self.pivot_offset.abs() - error).clamp_min(0))
        self.turn = torch.where(self.active, turn, self.turn)
        turned = (error <= 5) & (turn > 0) & (turn + 5.0001 >= self.pivot_offset.abs())
        landed = ((s["grounded_count"] == 6) & ~s["bucket_grounded"].bool()
                  & (s["linear_velocity"].norm(dim=1) <= 0.15)
                  & (s["angular_velocity"][:, 2].abs() <= math.radians(2))
                  & ((s["base_position"][:, :2] - self.start[:, :2]).norm(dim=1) <= 1))
        self.pivot_hold = torch.where(self.active & turned & landed, self.pivot_hold + PHYSICS_DT, 0.0)
        self.pivot_time += self.active * PHYSICS_DT
        self.pivot_error = error
        self.previous_support = self.active & support

    def step(self, actions):
        start_active = self.active.clone()
        total = torch.zeros_like(self.time)
        for _ in range(DECIMATION):
            self._tick_pivot_observations()
            self.s = self.world.step(torch.where(self.active, actions, self.brake), duration=PHYSICS_DT)
            s = self.s
            self.time += self.active * PHYSICS_DT
            pos = s["base_position"]
            up_z = 1 - 2 * s["base_quat"][:, 1:3].square().sum(dim=1)
            failure = (~torch.isfinite(pos).all(dim=1) | (pos[:, :2].abs().amax(dim=1) > 14)
                       | (pos[:, 2] < -1) | (up_z < 0.60))
            good = self.active & ~failure
            self.unstable |= self.active & failure
            delta = self.target[:, :2] - pos[:, :2]
            error = torch.rad2deg(delta_angle(torch.atan2(-delta[:, 1], delta[:, 0]) - heading(s["base_quat"])))
            self.error = torch.where(self.active, error.abs(), self.error)
            distance = footprint_distance(pos, self.cut)
            if not self.move:
                tip_distance = footprint_distance(s["tip_position"], self.cut)
                reward = (self.distance - distance + 0.25 * (self.tip_distance - tip_distance)) / self.initial_distance.clamp_min(1)
                total += torch.where(good, reward, 0.0)
                self.tip_distance = torch.where(good, tip_distance, self.tip_distance)
            self.distance = torch.where(self.active, distance, self.distance)
            near = distance <= 0.4
            if self.approach_only:
                success = good & near
            else:
                parked = (good & near & (s["drive"] == 0) & (s.get("track_turn", 0) == 0)
                          & (s["linear_velocity"][:, :2].norm(dim=1) <= 0.1)
                          & (s["angular_velocity"][:, 2].abs() <= math.radians(3)) & (s["grounded_count"] >= 4))
                self.parked_time = torch.where(parked, self.parked_time + PHYSICS_DT, 0.0)
                success = parked & (self.parked_time + 0.0001 >= 0.5)
                total += success.float()
            self.success |= success
            self.active = good & ~success & (self.time + 0.0001 < self.seconds)
        self.reward_sum += total
        done = start_active & ~self.active
        ready = (self.settling == 1).nonzero().flatten()
        self.settling = (self.settling - 1).clamp_min_(0)
        if ready.numel():
            self._start_settled(ready)
        return self.observation(), total, done
