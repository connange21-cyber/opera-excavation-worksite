"""Unity Worksite 4A scoop and 4B dump phases on the batched Isaac soil surrogate."""

import math

import torch

from .drive_task import DriveTask, footprint_distance
from .observations import _to_local, delta_angle, heading
from .soil_task_model import BUCKET_CAPACITY_M3, WorksiteSoil
from .task import DECIMATION, PHYSICS_DT


SCOOP_RETENTION_SECONDS = 2.0
SCOOP_RETENTION_FRACTION = .8
SCOOP_RETENTION_MIN_M3 = BUCKET_CAPACITY_M3 * SCOOP_RETENTION_FRACTION
DUMP_SUCCESS_FRACTION = .70


def _polar(radius, clockwise_degrees):
    angle = torch.deg2rad(clockwise_degrees)
    return torch.stack((radius * angle.cos(), -radius * angle.sin()), dim=1)


def _angle_deg(a, b):
    # atan2 handles aligned and opposite vectors without the acos singularities.
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    angle = torch.rad2deg(torch.atan2(det.abs(), (a * b).sum(dim=1)))
    valid = (a.square().sum(dim=1) > 1e-8) & (b.square().sum(dim=1) > 1e-8)
    return torch.where(valid, angle, 180.)


def _volume_feature(volume):
    return volume / (BUCKET_CAPACITY_M3 + volume.abs())


class SoilTask(DriveTask):
    end_names = ("running", "timeout", "unstable", "setup_timeout", "setup_unstable",
                 "loaded_before_alignment", "empty_bucket_aligned", "cut_target", "load_target",
                 "loaded_lift", "loaded_and_lifted", "source_retained_in_B")
    scoop_goals = ("empty_bucket_aligned", "cut_target", "load_target", "loaded_lift", "loaded_and_lifted")
    lift_load_fraction = SCOOP_RETENTION_FRACTION
    dump_success_bonuses = {1: 0., 2: 1.}
    dump_handoff_min_m3 = SCOOP_RETENTION_MIN_M3

    def __init__(self, world, num_envs, device, seconds, goal, seed, *, stage, phase, scoop_policy=None):
        if stage == "dump":
            if phase not in self.dump_success_bonuses:
                choices = ", ".join(f"4B-{p}" for p in self.dump_success_bonuses)
                raise ValueError(f"Available dump steps: {choices}.")
        elif stage != "scoop" or phase not in range(1, len(self.scoop_goals) + 1):
            raise ValueError(f"Select a scoop phase 1–{len(self.scoop_goals)} or a dump phase.")
        if (stage == "dump") != (scoop_policy is not None):
            raise ValueError("Only the dump stage uses a frozen scoop policy to prepare each load.")
        super().__init__(world, num_envs, device, seconds, goal, seed)
        self.world.soil_enabled = True
        self.stage, self.phase = stage, phase
        self.scoop_policy = scoop_policy.eval() if scoop_policy is not None else None
        self.scoop_phase = 5 if stage == "dump" else min(phase, 5)
        self.success_reason = "source_retained_in_B" if stage == "dump" else self.scoop_goals[phase - 1]
        self.soil = self.create_soil()
        self.fill = torch.zeros_like(self.cut)
        self.anchored_target = torch.zeros_like(self.cut[:, :2])
        self.needs_scoop = torch.zeros_like(self.active)
        self.alignment_finished = torch.zeros_like(self.active)
        self.end_codes = torch.zeros_like(self.brake)
        self.best_aim = torch.zeros_like(self.time)
        self.previous_aim = torch.zeros_like(self.time)
        self.initial_aim = torch.zeros_like(self.time)
        self.last_cut = torch.zeros_like(self.time)
        self.last_load = torch.zeros_like(self.time)
        self.last_lift = torch.zeros_like(self.time)
        self.minimum_loaded_z = torch.full_like(self.time, torch.inf)
        if self.scoop_phase == 5:
            # All lanes share a physical tick; resets clear only the affected column.
            ticks = math.ceil(SCOOP_RETENTION_SECONDS / PHYSICS_DT)
            self.retained_load_window = self.time.new_zeros((ticks, self.n))
            self.retained_load_slot = 0
            self.best_retained_load = torch.zeros_like(self.time)
            self.minimum_carry_z = torch.full_like(self.time, torch.inf)
        self.phase_score = torch.zeros_like(self.time)
        self.start_dump_load_m3 = torch.zeros_like(self.time)
        self.retained_at_start = torch.zeros_like(self.time)
        self.prior_delivery = torch.zeros_like(self.time)

    def create_soil(self):
        return WorksiteSoil(self.n, self.device)

    def _episode_mound_height(self, layout_height):
        return layout_height

    @property
    def learning_mask(self):
        return self.active & ~self.needs_scoop

    @property
    def scoop_retention_min_m3(self):
        return self.dump_handoff_min_m3 if self.stage == "dump" else SCOOP_RETENTION_MIN_M3

    @property
    def cut_m3(self):
        return self.soil.net_cut_m3

    @property
    def payload_a_m3(self):
        return self.soil.payload_a_m3

    @property
    def deposited_a_m3(self):
        return self.soil.retained_a_in_b_m3

    def _zones_too_close(self, cut, fill):
        delta = (cut - fill).abs()
        close = delta.amax(dim=1) < self.soil.box_width + .125
        minimum = self.soil.zone_min_gap_m
        if minimum > 0:
            clearance = (delta - self.soil.box_width).clamp_min(0.)
            close |= clearance.square().sum(dim=1) < minimum**2
        return close

    def _opposite_fill(self, cut):
        opposite = -cut
        # The outer reach gives the wider zones room even along a diagonal.
        extend = self._zones_too_close(cut, opposite)
        radius = cut.norm(dim=1, keepdim=True)
        layout_scale = getattr(self.world, "map_scale", 1)
        outer_radius = torch.full_like(radius, 4.2 * layout_scale)
        if layout_scale > 1:
            # The circumscribed disks give a conservative bound for any square orientation.
            required = self.soil.zone_min_gap_m + math.sqrt(2) * self.soil.box_width + .001 - radius
            outer_radius = torch.maximum(outer_radius, required)
        outer = opposite * (outer_radius / radius)
        return torch.where(extend[:, None], outer, opposite)

    def _spawn_parameters(self, ids):
        count = ids.numel()
        layout_scale = getattr(self.world, "map_scale", 1)
        yaw = self.draw(0, 360, count)
        joints = yaw.new_tensor([-46, 114, 46, 0]).expand(count, -1).clone()
        scale = self.soil.zone_length_scale
        if self.scoop_phase == 1:
            side = torch.where(self.draw(0, 1, count) < .5, -1., 1.)
            cut_bearing = yaw + side * self.draw(32, 65, count)
            radius = self.draw(3.6, 3.75, count)
            cut = _polar(radius, cut_bearing)
            fill_side = torch.where(self.draw(0, 1, count) < .5, -1., 1.)
            fill = _polar(self.draw(3.1, 4.2, count), cut_bearing + fill_side * self.draw(110, 160, count))
            overlap = self._zones_too_close(cut, fill)
            fill = torch.where(overlap[:, None], self._opposite_fill(cut), fill)
            crest = _polar(radius, cut_bearing + side * (16 * scale))
            mound_radius, height = self.draw(.75, .85, count), self.draw(.94, 1., count)
            joints[:, 0] += self.draw(2.85, 3.15, count)
        else:
            # Sample uniformly in the annulus and reject pairs with inadequate edge clearance.
            cut = yaw.new_zeros((count, 2))
            fill = torch.zeros_like(cut)
            remaining = torch.arange(count, device=self.device)
            for _ in range(128):
                n = remaining.numel()
                cut[remaining] = _polar(self.draw(3.1**2, 4.2**2, n).sqrt() * layout_scale, self.draw(0, 360, n))
                fill[remaining] = _polar(self.draw(3.1**2, 4.2**2, n).sqrt() * layout_scale, self.draw(0, 360, n))
                overlap = self._zones_too_close(cut[remaining], fill[remaining])
                remaining = remaining[overlap]
                if not remaining.numel():
                    break
            if remaining.numel():
                fill[remaining] = self._opposite_fill(cut[remaining])
            radius = cut.norm(dim=1)
            cut_bearing = torch.rad2deg(torch.atan2(-cut[:, 1], cut[:, 0]))
            crest = cut + self.draw(-.28, .28, count * 2).reshape(count, 2) * layout_scale
            mound_radius, height = self.draw(.9, 1.25, count), self.draw(.55, 1., count)
            joints[:, 0] += self.draw(-2, 3, count)
            joints[:, 1] += self.draw(-4, 2, count)
            joints[:, 2] += self.draw(-3, 3, count)
        if self.soil.zone_min_gap_m > 0 and self._zones_too_close(cut, fill).any().item():
            raise ValueError("The A/B footprints and minimum gap do not fit inside the sampling ranges.")
        self.fill[ids, :2], self.fill[ids, 2] = fill, -.05
        mound_radius *= scale
        if self.scoop_phase != 1 and self.soil.mound_radius_scale != 1.:
            half = self.soil.box_width / 2
            mound_radius = (mound_radius * self.soil.mound_radius_scale).clamp_max(half)
            room = (half - mound_radius)[:, None]
            crest = cut + (crest - cut).clamp(-room, room)
        self.soil.reset(ids, cut, fill, crest, mound_radius, self._episode_mound_height(height),
                        self.draw(.85, 1.15, count) * scale, self.draw(.55, 1., count) * self.soil.pit_depth_scale)
        return yaw, joints, cut_bearing - yaw, radius

    def _spawn(self, ids):
        super()._spawn(ids)
        self.cut[ids, 2] = .35
        self.target[ids] = self.cut[ids]
        self.needs_scoop[ids] = self.stage == "dump"
        self.end_codes[ids] = 0
        self.alignment_finished[ids] = False
        for field in (self.phase_score, self.last_cut, self.last_load, self.last_lift,
                      self.start_dump_load_m3, self.retained_at_start, self.prior_delivery):
            field[ids] = 0.
        self.minimum_loaded_z[ids] = torch.inf
        if self.scoop_phase == 5:
            self.retained_load_window[:, ids] = 0.
            self.best_retained_load[ids] = 0.
            self.minimum_carry_z[ids] = torch.inf

    def _start_settled(self, ids):
        self._reset_reference(ids)
        self.initial[ids] = self.pivot_offset[ids]
        self.error[ids] = self.initial[ids].abs()
        self.initial_distance[ids] = footprint_distance(self.s["base_position"][ids], self.cut[ids], self.soil.box_width)
        self.distance[ids] = self.initial_distance[ids]
        pivot = self.s["swing_position"][ids, :2]
        self.anchored_target[ids] = self.cut[ids, :2] - pivot
        angle = _angle_deg(self.s["tip_position"][ids, :2] - pivot, self.anchored_target[ids])
        self.best_aim[ids], self.initial_aim[ids], self.previous_aim[ids] = angle, angle, angle
        self.settling[ids] = 0
        self.active[ids] = True
        if getattr(self.world, "viewer", False):
            self.world.show_soil(self.soil, self.cut, self.fill, reframe=bool((ids == 0).any().item()))

    def observation(self):
        obs = super().observation(cut_width=self.soil.box_width)
        s = self.s
        relative = _to_local(s["base_quat"], self.fill - s["tip_position"])
        obs[:, 53], obs[:, 54], obs[:, 55] = -relative[:, 1] / 8, relative[:, 2] / 8, relative[:, 0] / 8
        obs[:, 56] = (self.soil.payload_m3 / BUCKET_CAPACITY_M3).clamp(0, 1)
        obs[:, 57], obs[:, 58] = _volume_feature(self.soil.net_fill_m3), _volume_feature(self.cut_m3)
        obs[:, 60] = _volume_feature(self.soil.cut_grid_m3.sum(dim=1))
        obs[:, 61] = _volume_feature(self.soil.fill_grid_m3.sum(dim=1))
        a = obs[:, 62:110].view(-1, 16, 3)
        b = obs[:, 110:158].view(-1, 16, 3)
        # Same size and global alignment. Translate each A cell to its matching B cell.
        dx, dy = (self.fill[:, :2] - self.cut[:, :2]).unbind(dim=1)
        yaw = heading(s["base_quat"])
        b[:, :, 0] = a[:, :, 0] + ((-dx * yaw.sin() - dy * yaw.cos()) / 8)[:, None]
        b[:, :, 1] = a[:, :, 1] + ((dx * yaw.cos() - dy * yaw.sin()) / 8)[:, None]
        a[:, :, 2] = self.soil.cut_grid_m3 / BUCKET_CAPACITY_M3
        b[:, :, 2] = self.soil.fill_grid_m3 / BUCKET_CAPACITY_M3
        return obs

    def _end(self, mask, reason):
        self.end_codes.masked_fill_(mask, self.end_names.index(reason))
        self.active &= ~mask

    def _alignment_reward(self, valid, tip_dir, live_target):
        s = self.s
        empty = self.soil.payload_m3 <= .001
        aim = _angle_deg(tip_dir, self.anchored_target)
        tracked = valid & empty
        scored = aim.clamp_min(5)
        progress = (self.best_aim.clamp_min(5) - scored).clamp_min(0)
        worsening = (scored - self.previous_aim.clamp_min(5)).clamp_min(0)
        reward = torch.where(tracked, (.60 * progress - .12 * worsening) / 180, 0.)
        self.best_aim = torch.where(tracked, torch.minimum(self.best_aim, aim), self.best_aim)
        self.previous_aim = torch.where(tracked, aim, self.previous_aim)
        score = torch.where(self.initial_aim <= 5, 1., (self.initial_aim - self.best_aim) /
                            (self.initial_aim - 5).clamp_min(1e-6)).clamp(0, 1)
        self.phase_score = torch.where(valid, score, self.phase_score)
        radius = live_target.norm(dim=1)
        at_rest = (empty & (_angle_deg(tip_dir, live_target) <= 5) & (radius >= 3.1) & (radius <= 4.2)
                   & (s["drive"] == 0) & (s.get("track_turn", 0) == 0)
                   & (s["grounded_count"] >= 4) & (s["swing_command"].abs() < .001)
                   & (s["linear_velocity"][:, :2].norm(dim=1) <= .10)
                   & (s["angular_velocity"].norm(dim=1) <= math.radians(3))
                   & (s["joint_velocity"][:, 3].abs() <= math.radians(2)))
        self.hold = torch.where(valid, torch.where(at_rest, self.hold + PHYSICS_DT, 0.), self.hold)
        self._end(valid & ~empty, "loaded_before_alignment")
        success = valid & (self.hold + .0001 >= .5)
        return reward + success.float(), success

    def _scoop_reward(self, valid):
        pivot = self.s["swing_position"][:, :2]
        tip = self.s["tip_position"]
        tip_dir, live_target = tip[:, :2] - pivot, self.cut[:, :2] - pivot
        if self.scoop_phase == 1:
            return self._alignment_reward(valid, tip_dir, live_target)
        aim = _angle_deg(tip_dir, live_target)
        tracking = valid & ~self.alignment_finished & (self.soil.payload_m3 <= .001)
        best = torch.minimum(self.best_aim, aim)
        gain = torch.where(tracking, .15 * (self.best_aim - best) / 180, 0.)
        self.best_aim = torch.where(tracking, best, self.best_aim)
        self.alignment_finished |= valid & ((self.soil.payload_m3 > .001) | (aim <= 5))
        cut = (self.cut_m3 / BUCKET_CAPACITY_M3).clamp(0, 1)
        gain += .25 * (cut - self.last_cut)
        self.last_cut = torch.where(valid, cut, self.last_cut)
        if self.scoop_phase == 2:
            self.phase_score = torch.where(valid, cut, self.phase_score)
            return gain, valid & (cut + 1e-6 >= 1)
        load = (self.payload_a_m3 / BUCKET_CAPACITY_M3).clamp(0, 1)
        gain += load - self.last_load
        self.last_load = torch.where(valid, load, self.last_load)
        if self.scoop_phase == 3:
            self.phase_score = torch.where(valid, load, self.phase_score)
            return gain, valid & (load + 1e-6 >= 1)
        loaded = load + 1e-6 >= self.lift_load_fraction
        low = torch.where(loaded, torch.minimum(self.minimum_loaded_z, tip[:, 2]), torch.inf)
        self.minimum_loaded_z = torch.where(valid, low, self.minimum_loaded_z)
        lift = ((tip[:, 2] - low) / .15).clamp(0, 1)
        gain += .35 * (lift - self.last_lift)
        self.last_lift = torch.where(valid, lift, self.last_lift)
        if self.scoop_phase == 4:
            self.phase_score = torch.where(valid, lift, self.phase_score)
            return gain, valid & (lift >= .999)
        clear = (tip[:, 2] >= self.soil.surface_height(tip) + .08) & ~self.s["bucket_grounded"].bool()
        # Existing policies observe this loaded-lift timer in slot 22.
        self.hold = torch.where(valid, torch.where(loaded & (lift >= .999) & clear,
                                                  self.hold + PHYSICS_DT, 0.), self.hold)
        # Partial A loads can also earn retention credit after a 15 cm lift.
        carry_low = torch.where(load > 0, torch.minimum(self.minimum_carry_z, tip[:, 2]), torch.inf)
        self.minimum_carry_z = torch.where(valid, carry_low, self.minimum_carry_z)
        elevated = tip[:, 2] - carry_low >= .15 * .999
        self.retained_load_window[self.retained_load_slot] = torch.where(valid & elevated & clear, load, 0.)
        self.retained_load_slot = (self.retained_load_slot + 1) % self.retained_load_window.size(0)
        # The smallest load across every tick in this window survived the full two seconds.
        held_load = self.retained_load_window.amin(dim=0)
        improvement = (held_load - self.best_retained_load).clamp_min(0)
        self.best_retained_load += improvement
        minimum = self.scoop_retention_min_m3 / BUCKET_CAPACITY_M3
        return gain + improvement, valid & (held_load + 1e-6 >= minimum)

    def _start_dump(self, ids):
        self.needs_scoop[ids] = False
        self.time[ids], self.hold[ids] = 0., 0.
        self._begin_deposit(ids)

    def _begin_deposit(self, ids):
        self.target[ids] = self.fill[ids]
        self.start_dump_load_m3[ids] = self.payload_a_m3[ids]
        self.retained_at_start[ids] = self.deposited_a_m3[ids]
        self._reset_reference(ids)

    def _dump_reward(self, valid, *, phase=None):
        phase = self.phase if phase is None else phase
        delivered = ((self.deposited_a_m3 - self.retained_at_start) /
                     self.start_dump_load_m3.clamp_min(1e-8)).clamp(0, 1)
        gain = delivered - self.prior_delivery
        self.prior_delivery = torch.where(valid, delivered, self.prior_delivery)
        if phase == 1:
            self.phase_score = torch.where(valid, (delivered / DUMP_SUCCESS_FRACTION).clamp(0, 1), self.phase_score)
        success = valid & (delivered + 1e-6 >= DUMP_SUCCESS_FRACTION)
        return gain + self.dump_success_bonuses[phase] * success.float(), success

    def _select_primitives(self, actions):
        if self.scoop_policy is not None:
            setup = (self.active & self.needs_scoop).nonzero().flatten()
            if setup.numel():
                logits, _ = self.scoop_policy(self.observation()[setup])
                actions = actions.clone()
                actions[setup] = logits.argmax(dim=1)
        return actions

    def _task_reward(self, action_boundary):
        if self.stage == "scoop":
            valid = self.active.clone()
            gain, success = self._scoop_reward(valid)
        else:
            valid = self.learning_mask
            _, loaded_lifted = self._scoop_reward(self.active & self.needs_scoop)
            gain, success = self._dump_reward(valid)
            if action_boundary:
                transferring = loaded_lifted.nonzero().flatten()
                if transferring.numel():
                    self._start_dump(transferring)
        return torch.where(valid, gain, 0.), success

    @torch.no_grad()
    def step(self, actions):
        total, done = self._step_primitives(self._select_primitives(actions))
        return self.observation(), total, done

    def _step_primitives(self, actions):
        start_active = self.active.clone()
        total = torch.zeros_like(self.time)
        for tick in range(DECIMATION):
            self._tick_pivot_observations()
            old_tip = self.s["tip_position"]
            s = self.s = self.world.step(torch.where(self.active, actions, self.brake), duration=PHYSICS_DT)
            self.time += self.active * PHYSICS_DT
            pos, quat, tip = s["base_position"], s["base_quat"], s["tip_position"]
            up_z = 1 - 2 * quat[:, 1:3].square().sum(dim=1)
            finite = (torch.isfinite(pos).all(dim=1) & torch.isfinite(quat).all(dim=1)
                      & torch.isfinite(tip).all(dim=1) & torch.isfinite(s["bucket_quat"]).all(dim=1))
            unstable = self.active & (~finite | (pos[:, :2].abs().amax(dim=1) > 14 * getattr(self.world, "map_scale", 1))
                                      | (pos[:, 2] < -1) | (up_z < .60))
            self.unstable |= unstable
            self._end(unstable & self.needs_scoop, "setup_unstable")
            self._end(unstable & ~self.needs_scoop, "unstable")
            self.soil.step(old_tip, tip, s["joint_position"][:, 2], self.active, PHYSICS_DT,
                           bucket_quat=s["bucket_quat"])
            delta = self.target[:, :2] - pos[:, :2]
            bearing = torch.atan2(-delta[:, 1], delta[:, 0])
            self.error = torch.where(self.active, torch.rad2deg(delta_angle(bearing - heading(quat))).abs(), self.error)
            distance = footprint_distance(pos, self.cut, self.soil.box_width)
            self.distance = torch.where(self.active, distance, self.distance)
            gain, success = self._task_reward(tick + 1 == DECIMATION)
            total += gain
            self.success |= success
            self.phase_score.masked_fill_(success, 1.)
            self._end(success, self.success_reason)
            timeout = self.active & (self.time + .0001 >= self.seconds)
            self._end(timeout & self.needs_scoop, "setup_timeout")
            self._end(timeout & ~self.needs_scoop, "timeout")
        self.reward_sum += total
        done = start_active & ~self.active
        ready = (self.settling == 1).nonzero().flatten()
        self.settling = (self.settling - 1).clamp_min_(0)
        if ready.numel():
            self._start_settled(ready)
        return total, done
