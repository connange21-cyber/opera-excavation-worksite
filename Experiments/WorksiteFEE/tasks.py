"""Expose one policy interface to stage actors and to the manager's frozen experts."""

import math
import torch
from Experiments.IsaacPivot.drive_task import DriveTask, footprint_distance
from Experiments.IsaacPivot.move_task import MoveTask
from Experiments.IsaacPivot.observations import marker_heading_error
from Experiments.IsaacPivot.soil_task import SoilTask
from Experiments.IsaacPivot.soil_task_model import BUCKET_CAPACITY_M3
from Experiments.IsaacPivot.task import FEE_HEADING_HOLD_SECONDS, FEE_HEADING_TOLERANCE_DEG, PHYSICS_DT, PivotTask
from .fee_model import sample_mound_height


class LoadObservations:
    def observation(self):
        return torch.cat((super().observation(), self.world.tail), dim=1)


class FeeDrive(LoadObservations, DriveTask):
    pass


def _write_marker_bearing(obs, position, orientation, target):
    error = marker_heading_error(position, orientation, target)
    sine, cosine = torch.sin(error), torch.cos(error)
    obs[:, 2], obs[:, 3] = sine, cosine
    obs[:, 8], obs[:, 9] = (3 * sine).clamp(-1, 1), cosine
    return obs


class FeePivot(LoadObservations, PivotTask):
    heading_align = True

    def __init__(self, world, num_envs, device, seconds, goal, seed, phase=1, simple_turn_test=False):
        if phase != 1 or simple_turn_test:
            raise ValueError("FEE pivot has one phase: 2-1 heading_align.")
        super().__init__(world, num_envs, device, seconds, goal, seed, phase=phase)
        self.success_reason = "heading_aligned"
        self.last_valid_error = torch.full_like(self.error, math.nan)
        self.heading_hold_ticks = torch.zeros_like(self.brake)

    @property
    def heading_hold_s(self):
        return self.heading_hold_ticks * PHYSICS_DT

    def _spawn(self, ids):
        super()._spawn(ids)
        self.heading_hold_ticks[ids] = 0
        self.last_valid_error[ids] = math.nan

    def _start_settled(self, ids):
        super()._start_settled(ids)
        # Set the progress baseline only after settling and placement of the final marker.
        signed = torch.rad2deg(marker_heading_error(
            self.s["base_position"][ids], self.s["base_quat"][ids], self.target[ids], undefined=math.nan))
        self.last_valid_error[ids] = signed.abs()
        self.initial[ids] = torch.nan_to_num(signed, nan=180.)
        self.error[ids] = self.initial[ids].abs()

    def _heading_progress_reward(self, good):
        signed = torch.rad2deg(marker_heading_error(
            self.s["base_position"], self.s["base_quat"], self.target, undefined=math.nan))
        error = signed.abs()
        valid = good & torch.isfinite(error)
        has_baseline = torch.isfinite(self.last_valid_error)
        self.initial = torch.where(valid & ~has_baseline, signed, self.initial)
        scale = self.initial.abs().clamp_min(FEE_HEADING_TOLERANCE_DEG)
        change = (self.last_valid_error - error) / scale
        progress = torch.where(valid & has_baseline, change, 0.)
        # Preserve the last real angle when directly over the marker. The 180° display
        # value must not create a penalty on arrival or a spurious bonus on departure.
        self.last_valid_error = torch.where(valid, error, self.last_valid_error)
        aligned = valid & (error <= FEE_HEADING_TOLERANCE_DEG + 1e-5)
        self.heading_hold_ticks = torch.where(self.active, (self.heading_hold_ticks + 1) * aligned,
                                             self.heading_hold_ticks)
        success = aligned & (self.heading_hold_ticks >= round(FEE_HEADING_HOLD_SECONDS / PHYSICS_DT))
        return torch.nan_to_num(error, nan=180.), success, progress + success.float()

    def observation(self):
        return _write_marker_bearing(super().observation(), self.s["base_position"],
                                     self.s["base_quat"], self.target)


class FeeMove(LoadObservations, MoveTask):
    def expert_observations(self, observations, ids, option):
        selected = super().expert_observations(observations, ids, option)
        if option == 1:
            _write_marker_bearing(selected, self.s["base_position"][ids], self.s["base_quat"][ids],
                                  self.target[ids])
        return selected


class FeeSoil(LoadObservations, SoilTask):
    dump_success_bonuses = {1: 1.}
    dump_approach_scale = .30
    dump_handoff_min_m3 = .045
    learns_scoop_and_dump = False

    def __init__(self, world, num_envs, device, seconds, goal, seed, *, stage, phase, scoop_policy=None):
        super().__init__(world, num_envs, device, seconds, goal, seed,
                         stage=stage, phase=phase, scoop_policy=scoop_policy)
        self.records_dump_metrics = stage == "dump" or self.learns_scoop_and_dump
        if self.records_dump_metrics:
            self.initial_dump_distance = torch.zeros_like(self.time)
            self.best_dump_distance = torch.zeros_like(self.time)
            self.dump_approach_reward = torch.zeros_like(self.time)
            self.peak_dump_entry_load_m3 = torch.zeros_like(self.time)

    def _spawn(self, ids):
        super()._spawn(ids)
        if self.records_dump_metrics:
            for field in (self.initial_dump_distance, self.best_dump_distance,
                          self.dump_approach_reward, self.peak_dump_entry_load_m3):
                field[ids] = 0.

    def _begin_deposit(self, ids):
        super()._begin_deposit(ids)
        distance = footprint_distance(self.s["tip_position"][ids], self.fill[ids], self.soil.box_width)
        self.initial_dump_distance[ids] = self.best_dump_distance[ids] = distance
        self.dump_approach_reward[ids] = 0.
        self.peak_dump_entry_load_m3[ids] = torch.where(distance == 0, self.payload_a_m3[ids], 0.)

    def _dump_reward(self, valid, *, phase=None):
        gain, success = super()._dump_reward(valid, phase=phase)
        distance = footprint_distance(self.s["tip_position"], self.fill, self.soil.box_width)
        # Consume newly crossed distance even with an empty bucket. Reloading or
        # re-entering the same stretch must never earn a second approach payment.
        best = torch.where(valid, torch.minimum(distance, self.best_dump_distance), self.best_dump_distance)
        advance = (self.best_dump_distance - best) / self.initial_dump_distance.clamp_min(1e-5)
        load_fraction = (self.payload_a_m3 / self.start_dump_load_m3.clamp_min(1e-8)).clamp(0, 1)
        approach = torch.where(valid & (self.initial_dump_distance > 1e-5),
                               self.dump_approach_scale * advance * load_fraction, 0.)
        self.best_dump_distance = best
        self.dump_approach_reward += approach
        self.peak_dump_entry_load_m3 = torch.where(
            valid & (distance == 0), torch.maximum(self.peak_dump_entry_load_m3, self.payload_a_m3),
            self.peak_dump_entry_load_m3)
        return gain + approach, success

    def create_soil(self):
        from .physical_soil import PhysicalSoil
        return PhysicalSoil(self.world)

    def _episode_mound_height(self, layout_height):
        world = self.world
        if "mound_height_m" not in world.settings:
            return layout_height
        # Physics reset assigns these same start IDs in this order immediately
        # after the terrain reset. A lane can restart while its neighbours keep digging.
        first = world.next_material_episode
        return layout_height.new_tensor([
            sample_mound_height(world.settings, world.material_seed, episode)
            for episode in range(first, first + len(layout_height))
        ])


class FeeScoopDeliver(FeeSoil):
    """The same trainable scoop actor operates from empty bucket through deposition."""

    scoop_goals = (*FeeSoil.scoop_goals, "source_retained_in_B")
    learns_scoop_and_dump = True
    lift_load_fraction = FeeSoil.dump_handoff_min_m3 / BUCKET_CAPACITY_M3

    @property
    def scoop_retention_min_m3(self):
        return self.dump_handoff_min_m3

    def _task_reward(self, action_boundary):
        digging = self.active & (self.start_dump_load_m3 == 0.)
        delivering = self.active & ~digging
        scoop_gain, ready = self._scoop_reward(digging)
        dump_gain, success = self._dump_reward(delivering, phase=1)
        if action_boundary:
            ids = ready.nonzero().flatten()
            if ids.numel():
                self._begin_deposit(ids)
        gain = torch.where(digging, scoop_gain, torch.where(delivering, dump_gain, 0.))
        return gain, success
