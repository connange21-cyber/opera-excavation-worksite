"""Worksite 3-1. The manager chooses between two frozen Unity experts on one live excavator."""

import torch

from .drive_task import DriveTask
from .task import DECISION_DT, SETTLE_DECISIONS


class MoveTask(DriveTask):
    primitive_steps = 5
    decision_dt = primitive_steps * DECISION_DT

    def __init__(self, world, num_envs, device, seconds, goal, seed, drive_policy, pivot_policy):
        super().__init__(world, num_envs, device, seconds, goal, seed, phase=1, move=True)
        self.experts = (drive_policy.eval(), pivot_policy.eval())
        self.last_option = torch.full_like(self.brake, -1)
        self.queued_resets = torch.zeros_like(self.active)
        self.last_step_duration = 0.0

    def reset(self, count):
        self.last_option.fill_(-1)
        self.queued_resets.zero_()
        return super().reset(count)

    def reset_lanes(self, ids):
        # Reserve the new episodes now. Their 0.6 s physical reset must finish on
        # a manager decision boundary, so an observation can select their first option.
        self.last_option[ids] = -1
        self.queued_resets[ids] = True
        return self.observation()

    def expert_observations(self, observations, ids, option):
        return observations[ids]

    @torch.no_grad()
    def step(self, options):
        active = self.active.clone()
        queued = self.queued_resets.nonzero().flatten()
        ongoing = bool(active.any().item())
        steps = self.primitive_steps if ongoing else SETTLE_DECISIONS
        starting_pivot = (active & (options == 1) & (self.last_option != 1)).nonzero().flatten()
        if starting_pivot.numel():
            obs = self.begin_pivot_option(starting_pivot)
        else:
            obs = self.observation()
        self.last_option[active] = options[active]
        self.world.separate_travel_and_swing = (self.last_option == 1)
        total = torch.zeros_like(self.time)
        self.last_step_duration = 0.0

        for k in range(steps):
            if queued.numel() and k == steps - SETTLE_DECISIONS:
                obs = super().reset_lanes(queued)
                self.queued_resets[queued] = False
            primitive = self.brake.clone()
            for option, expert in enumerate(self.experts):
                ids = (self.active & (self.last_option == option)).nonzero().flatten()
                if ids.numel():
                    logits, _ = expert(self.expert_observations(obs, ids, option))
                    primitive[ids] = logits.argmax(dim=1)
            obs, reward, _ = super().step(primitive)
            self.last_step_duration += DECISION_DT
            total += reward
            if not queued.numel() and not self.active.any().item():
                break

        return obs, total, active & ~self.active
