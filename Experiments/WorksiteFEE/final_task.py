"""Train a manager over the frozen 3-1 navigation and 4B-1 earthwork policies."""

import torch
from torch.nn.functional import normalize

from Experiments.IsaacPivot.observations import observe
from Experiments.IsaacPivot.soil_task import DUMP_SUCCESS_FRACTION, SCOOP_RETENTION_MIN_M3
from Experiments.IsaacPivot.soil_task_model import BUCKET_CAPACITY_M3
from Experiments.IsaacPivot.task import DECISION_DT, PHYSICS_DT, SENSORS, SETTLE_DECISIONS
from .tasks import FeeSoil, _write_marker_bearing


class FeeFinal(FeeSoil):
    dump_handoff_min_m3 = SCOOP_RETENTION_MIN_M3
    primitive_steps = 5
    decision_dt = primitive_steps * DECISION_DT
    stand_off_m = 3.65
    reload_below_m3 = .008

    def __init__(self, world, num_envs, device, seconds, goal, seed, experts):
        super().__init__(world, num_envs, device, seconds, goal, seed,
                         stage="dump", phase=1, scoop_policy=experts["scoop"])
        self.experts = experts
        self.nav_option = torch.full_like(self.brake, -1)
        self.last_option = torch.full_like(self.brake, -1)
        self.queued_resets = torch.zeros_like(self.active)
        self.staging_a = torch.zeros_like(self.cut)
        self.staging_b = torch.zeros_like(self.cut)
        self.first_load = torch.zeros_like(self.time)
        self.earth_time = torch.zeros_like(self.time)
        self.best_a_distance = torch.zeros_like(self.time)
        self.best_b_distance = torch.zeros_like(self.time)
        self.best_cut = torch.zeros_like(self.time)
        self.move_seconds = torch.zeros_like(self.time)
        self.earthwork_seconds = torch.zeros_like(self.time)
        self.handoffs = torch.zeros_like(self.brake)
        self.last_step_duration = 0.

    @property
    def learning_mask(self):
        return self.active

    def _spawn_parameters(self, ids):
        yaw, joints, bearing, radius = super()._spawn_parameters(ids)
        # Start the trip to A in the same road pose distribution as 3-1.
        count = ids.numel()
        joints[:, 0] = self.draw(-36., -28., count)
        joints[:, 1] = self.draw(96., 104., count)
        joints[:, 2] = self.draw(54., 61., count)
        return yaw, joints, bearing, radius

    def _spawn(self, ids):
        super()._spawn(ids)
        cut, fill = self.cut[ids, :2], self.fill[ids, :2]
        self.staging_a[ids, :2] = cut - self.stand_off_m * normalize(cut)
        self.staging_b[ids, :2] = fill + self.stand_off_m * normalize(cut - fill)
        self.nav_option[ids] = self.last_option[ids] = -1
        for field in (self.first_load, self.earth_time, self.move_seconds, self.earthwork_seconds,
                      self.best_a_distance, self.best_b_distance, self.best_cut, self.handoffs):
            field[ids] = 0

    def _distances(self):
        position = self.s["base_position"][:, :2]
        return tuple((goal[:, :2] - position).norm(dim=1)
                     for goal in (self.staging_a, self.staging_b))

    def _start_settled(self, ids):
        super()._start_settled(ids)
        a, b = self._distances()
        self.best_a_distance[ids], self.best_b_distance[ids] = a[ids], b[ids]

    def reset_lanes(self, ids):
        self.queued_resets[ids] = True
        return self.observation()

    def observation(self):
        soil_obs = super().observation()
        a, b = self._distances()
        return torch.cat((soil_obs, torch.stack((a / 10., b / 10., (~self.needs_scoop).float(),
                                               self.prior_delivery), dim=1)), dim=1)

    def _navigation_input(self):
        obs = observe(
            **{key: self.s[key] for key in SENSORS}, goal_position=self.target, cut_center=self.target,
            start_position=self.start, start_heading=self.start_yaw, goal_heading=self.goal_yaw,
            elapsed=self.pivot_time, episode_seconds=45., rear_turn=torch.deg2rad(self.turn),
            hold_seconds=self.pivot_hold, pivot_heading=self.cached_heading,
        )
        return torch.cat((obs, self.world.tail), dim=1)

    def _start_dump(self, ids):
        elapsed = self.time[ids].clone()
        retained = self.retained_at_start[ids].clone()
        initial = self.first_load[ids].clone()
        super()._start_dump(ids)
        self.first_load[ids] = torch.where(initial > 0, initial, self.start_dump_load_m3[ids])
        self.start_dump_load_m3[ids] = self.first_load[ids]
        self.retained_at_start[ids] = torch.where(initial > 0, retained, self.retained_at_start[ids])
        _, distance_b = self._distances()
        self.best_b_distance[ids] = torch.where(initial > 0, self.best_b_distance[ids], distance_b[ids])
        self.time[ids], self.earth_time[ids] = elapsed, 0.
        self.handoffs[ids] += 1

    def _task_reward(self, action_boundary):
        active = self.active.clone()
        setup = active & self.needs_scoop
        working = active & (self.last_option == 1)
        self.earth_time += working * PHYSICS_DT
        self.move_seconds += (active & (self.last_option == 0)) * PHYSICS_DT
        self.earthwork_seconds += working * PHYSICS_DT
        a, b = self._distances()
        new_a = torch.where(setup, torch.minimum(a, self.best_a_distance), self.best_a_distance)
        carrying = active & ~self.needs_scoop
        new_b = torch.where(carrying, torch.minimum(b, self.best_b_distance), self.best_b_distance)
        approach = .06 * (self.best_a_distance - new_a) + .03 * (self.best_b_distance - new_b)
        self.best_a_distance, self.best_b_distance = new_a, new_b
        previous_held = self.best_retained_load.clone()
        _, lifted = self._scoop_reward(setup)
        cut = torch.where(setup, torch.maximum(self.best_cut, (self.cut_m3 / BUCKET_CAPACITY_M3).clamp(0, 1)),
                          self.best_cut)
        scoop_gain = .10 * (cut - self.best_cut) + .35 * (self.best_retained_load - previous_held)
        self.best_cut = cut
        # Score net changes to soil of A origin on the physical terrain in B, even on a later trip.
        dump_gain, success = self._dump_reward(active & (self.first_load > 0))
        if action_boundary:
            reload = (carrying & ~success & (self.payload_a_m3 < self.reload_below_m3)).nonzero().flatten()
            self.needs_scoop[reload] = True
            self.earth_time[reload] = self.hold[reload] = 0.
            self.last_load[reload] = self.last_lift[reload] = 0.
            self.minimum_loaded_z[reload] = self.minimum_carry_z[reload] = torch.inf
            self.retained_load_window[:, reload] = 0.
            transferring = lifted.nonzero().flatten()
            if transferring.numel():
                self._start_dump(transferring)
        self.phase_score = (self.prior_delivery / DUMP_SUCCESS_FRACTION).clamp(0, 1)
        reward = approach + scoop_gain + dump_gain + 2. * success.float()
        return reward - active * (.003 * PHYSICS_DT), success

    @torch.no_grad()
    def step(self, options):
        active = self.active.clone()
        queued = self.queued_resets.nonzero().flatten()
        steps = self.primitive_steps if active.any().item() else SETTLE_DECISIONS
        self.last_option[active] = options[active]
        total = torch.zeros_like(self.time)
        self.last_step_duration = 0.
        for index in range(steps):
            if queued.numel() and index == steps - SETTLE_DECISIONS:
                self._spawn(queued)
                self.queued_resets[queued] = False
            move = self.active & (self.last_option == 0)
            earth = self.active & (self.last_option == 1)
            target_a = torch.where(move[:, None], self.staging_a, self.cut)
            target_b = torch.where(move[:, None], self.staging_b, self.fill)
            target = torch.where(self.needs_scoop[:, None], target_a, target_b)
            changed = self.active & (target != self.target).any(dim=1)
            self.target = target
            if index == 0:
                changed |= move & (self.nav_option < 0)
            self.nav_option[~move | changed] = -1
            changed_ids = changed.nonzero().flatten()
            if changed_ids.numel():
                self._reset_reference(changed_ids)
            select = (move & ((self.nav_option < 0) | (index == 0))).nonzero().flatten()
            if select.numel():
                navigation = self.experts["move"](self._navigation_input()[select])[0].argmax(dim=1)
                entering_pivot = select[(navigation == 1) & (self.nav_option[select] != 1)]
                if entering_pivot.numel():
                    self._reset_reference(entering_pivot)
                self.nav_option[select] = navigation
            primitive = self.brake.clone()
            self.world.separate_travel_and_swing = move & (self.nav_option == 1)
            if move.any().item():
                nav_obs = self._navigation_input()
                for action, name in enumerate(("drive", "pivot")):
                    ids = (move & (self.nav_option == action)).nonzero().flatten()
                    if ids.numel():
                        state = nav_obs[ids]
                        if name == "pivot":
                            _write_marker_bearing(state, self.s["base_position"][ids],
                                                  self.s["base_quat"][ids], self.target[ids])
                        primitive[ids] = self.experts[name](state)[0].argmax(dim=1)
            if earth.any().item():
                soil_obs = super().observation()
                soil_obs[:, 59] = (1. - self.earth_time / 60.).clamp(0, 1)
                for mask, expert in ((self.needs_scoop, self.scoop_policy), (~self.needs_scoop, self.experts["dump"])):
                    ids = (earth & mask).nonzero().flatten()
                    if ids.numel():
                        primitive[ids] = expert(soil_obs[ids])[0].argmax(dim=1)
            gain, finished = self._step_primitives(primitive)
            penalty = (finished & self.unstable).float()
            self.reward_sum -= penalty
            total += gain - penalty
            self.last_step_duration += DECISION_DT
            if not queued.numel() and not self.active.any().item() and not self.settling.any().item():
                break
        return self.observation(), total, active & ~self.active
