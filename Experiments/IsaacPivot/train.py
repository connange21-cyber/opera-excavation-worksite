"""Train or replay Unity Worksite policies with Isaac Lab."""

import argparse
import csv
from collections import deque
from contextlib import contextmanager
from datetime import datetime
import json
import math
from pathlib import Path
import shutil
import sys
import traceback
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import torch
from torch.distributions import Categorical

from .policy import WorksitePolicy, load_unity, save_unity
from .task import (
    FEE_HEADING_HOLD_SECONDS, FEE_HEADING_TOLERANCE_DEG, PivotTask,
    SIMPLE_TURN_STOP_SECONDS, SIMPLE_TURN_STOP_SPEED, SIMPLE_TURN_STOP_YAW_RATE_DEG,
    SIMPLE_TURN_SUCCESS_REWARD, SIMPLE_TURN_TEETH_COST_PER_SECOND, SIMPLE_TURN_TOLERANCE_DEG,
)

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "UserSettings" / "IsaacPivot" / "runs"
WORKSITE_RUNS = ROOT / "UserSettings" / "IsaacWorksite" / "runs"
FEE_RUNS = ROOT / "UserSettings" / "WorksiteFEE" / "runs"
STEPS = {
    "1-1": ("drive", 1, "approach"), "1-2": ("drive", 2, "park"),
    "2-1": ("pivot", 1, "rear_contact"), "2-2": ("pivot", 2, "turn"),
    "2-3": ("pivot", 3, "land"), "3-1": ("move", 1, "park"),
    "4A-1": ("scoop", 1, "align"), "4A-2": ("scoop", 2, "cut"), "4A-3": ("scoop", 3, "load"),
    "4A-4": ("scoop", 4, "lift"), "4A-5": ("scoop", 5, "hold"),
    "4A-6": ("scoop", 6, "scoop_and_deposit"),
    "4B-1": ("dump", 1, "deposit"), "4B-2": ("dump", 2, "deliver"),
    "5-1": ("final", 1, "move_and_earthwork"),
}
CHILDREN = {"move": ("drive", "pivot"), "dump": ("scoop",),
            "final": ("move", "dump", "drive", "pivot", "scoop")}
SOIL_STAGES = ("scoop", "dump", "final")
SOIL_METRICS = ("cut_m3", "payload_a_m3", "deposited_a_m3", "start_dump_load_m3", "phase_score")
FEE_DUMP_METRICS = ("dump_approach_reward", "peak_dump_entry_load_m3")
FEE_MOUND_METRICS = ("initial_mound_height_m", "initial_mound_volume_m3")
FINAL_METRICS = ("move_seconds", "earthwork_seconds", "handoffs")


def policy_run(path):
    folder = path.expanduser().resolve().parent
    return folder.parent.parent if folder.parent.name == "checkpoints" else folder


class ScoopMastery:
    """First window of 100 completed episodes with strictly more than 95% full-score successes."""

    window_size = 100
    required_successes = 96

    def __init__(self):
        self.window = deque(maxlen=self.window_size)
        self.full_score_successes = 0
        self.episodes_added = 0
        self.end_episode = 0
        self.threshold_episode = None

    @property
    def passed(self):
        return self.threshold_episode is not None

    def record(self, episode, success, phase_score):
        self.episodes_added += 1
        self.end_episode = episode
        # Other lanes can finish on the very same physics step. Count and save all of
        # them, but retain the first qualifying window for the promotion decision.
        if self.passed:
            return
        if len(self.window) == self.window_size:
            self.full_score_successes -= self.window[0]
        full_score = bool(success) and phase_score >= 1.0 - 1e-6
        self.window.append(full_score)
        self.full_score_successes += full_score
        if len(self.window) == self.window_size and self.full_score_successes >= self.required_successes:
            self.threshold_episode = episode


def read_expert(stage, path, device, *, fee=False):
    policy = WorksitePolicy(stage, fee=fee).to(device)
    load_unity(path, policy)
    return policy.eval().requires_grad_(False)


def make_task(world, args, run_dir=None):
    from .drive_task import DriveTask
    from .move_task import MoveTask
    from .soil_task import SoilTask
    pivot_type = PivotTask
    fee = getattr(args, "fee", False)
    if fee:
        from Experiments.WorksiteFEE.tasks import FeeDrive, FeeMove, FeePivot, FeeSoil
        DriveTask, MoveTask, pivot_type, SoilTask = FeeDrive, FeeMove, FeePivot, FeeSoil
    world.show_footprint = args.stage in ("drive", "move")
    task_args = (world, args.envs, torch.device(args.device), args.seconds, args.goal, args.seed)
    experts = {}
    for child in CHILDREN.get(args.stage, ()):
        source = getattr(args, child + "_policy")
        if run_dir is not None:
            # The source run may still be training. Use its frozen copy for this run.
            path = run_dir / "children" / child / "policy.bin"
            path.parent.mkdir(parents=True)
            shutil.copyfile(source, path)
            source = path
        experts[child] = read_expert(child, source, args.device, fee=fee)
    if args.stage == "drive":
        task = DriveTask(*task_args, phase=args.phase)
    elif args.stage == "move":
        task = MoveTask(*task_args, experts["drive"], experts["pivot"])
    elif args.stage == "final":
        from Experiments.WorksiteFEE.final_task import FeeFinal
        task = FeeFinal(*task_args, experts)
    elif args.step == "4A-6":
        from Experiments.WorksiteFEE.tasks import FeeScoopDeliver
        task = FeeScoopDeliver(*task_args, stage="scoop", phase=args.phase)
    elif args.stage in SOIL_STAGES:
        task = SoilTask(*task_args, stage=args.stage, phase=args.phase, scoop_policy=experts.get("scoop"))
    else:
        world.separate_travel_and_swing = True
        task = pivot_type(*task_args, phase=args.phase, simple_turn_test=args.simple_turn_test)
    if fee:
        world.task = task
    return task


@torch.no_grad()
def preview(world, args, *, result=None):
    """Use the same greedy actor rule as Unity's preview, with fixed policy weights."""
    policy = read_expert(args.stage, args.preview, args.device, fee=getattr(args, "fee", False))
    task = make_task(world, args)
    count = min(args.envs, args.episodes)
    unstarted = args.episodes - count
    obs = task.reset(count)
    completed = successes = 0
    stats = getattr(world, "preview_metrics", None)
    panel = getattr(world, "load_panel", None) if stats is not None else None
    if panel is not None:
        stats.update_panel(panel, args.episodes, task, torch.zeros_like(task.active))
    next_panel_update = 0.
    last_option = None
    label = f"{args.step} simple turn" if args.simple_turn_test else args.step
    print(f"Isaac preview {label} | {args.preview} | {args.episodes} episodes", flush=True)
    if getattr(args, "preview_soil", None) is not None:
        unit_weight, cohesion, friction = args.preview_soil
        print(f"Fixed preview soil | unit weight {unit_weight:g} kN/m³ | cohesion {cohesion:g} kPa "
              f"| friction angle {friction:g} deg", flush=True)
    while completed < args.episodes:
        valid = getattr(task, "learning_mask", task.active)[:, None]
        inputs = torch.where(valid, obs, 0.0)
        if not torch.isfinite(inputs).all():
            raise RuntimeError("Non-finite observation during policy playback.")
        logits, _ = policy(inputs)
        actions = logits.argmax(dim=1)
        if args.stage in ("move", "final") and args.envs == 1 and task.active[0].item():
            option = actions[0].item()
            expert = ("drive", "pivot")[option] if args.stage == "move" else (
                "move" if option == 0 else "scoop" if task.needs_scoop[0].item() else "dump")
            if expert != last_option:
                print(f"preview {completed + 1} | {task.time[0].item():.2f}s | "
                      f"expert {expert}", flush=True)
                last_option = expert
        obs, _, done = task.step(actions)
        finished = done.nonzero().flatten()
        if finished.numel():
            last_option = None
            signals = [task.success, task.unstable, task.reward_sum, task.time]
            if getattr(task, "heading_align", False):
                signals.extend((task.initial, task.error, task.heading_hold_s))
            elif args.simple_turn_test:
                signals.extend((task.error, task.turn_stop_seconds, task.teeth_contact_seconds))
            elif args.stage in SOIL_STAGES:
                signals.extend((task.end_codes, task.cut_m3, task.payload_a_m3, task.deposited_a_m3))
            metrics = torch.stack(signals, dim=1)[finished]
            for success, unstable, reward, elapsed, *extra in metrics.tolist():
                completed += 1
                successes += int(success)
                end = task.success_reason if success else ("unstable" if unstable else "timeout")
                detail = ""
                if getattr(task, "heading_align", False):
                    initial, error, held = extra
                    detail = (f" | initial {initial:+.3f} deg | terminal error {error:.3f} deg"
                              f" | aligned {held:.2f}s")
                elif args.simple_turn_test:
                    error, stopped, teeth = extra
                    detail = f" | error {error:.3f} deg | aligned stop {stopped:.2f}s | teeth {teeth:.2f}s"
                elif args.stage in SOIL_STAGES:
                    code, cut, load, delivered = extra
                    end = task.end_names[int(code)]
                    detail = f" | A net cut {1000*cut:.1f} L | A in bucket {1000*load:.1f} L | A in B {1000*delivered:.1f} L"
                print(f"preview {completed}/{args.episodes} | {end} | reward {reward:+.3f} | {elapsed:.2f}s{detail}",
                      flush=True)
            if stats is not None:
                stats.finish(finished, task)
                means = stats.summary()
                force = means["mean_blade_reaction_n"]
                force_label = f"{force:,.1f} N" if force is not None else "-- N"
                print(f"Preview means ({completed}/{args.episodes}) | blade reaction during soil contact {force_label} "
                      f"({means['blade_contact_seconds']:.2f} s contact) | reward {means['mean_episode_reward']:+.3f} | "
                      f"A gross cut {means['mean_cut_a_l']:,.2f} L | B net fill {means['mean_fill_b_l']:+,.2f} L",
                      flush=True)
        if panel is not None and (finished.numel() or perf_counter() >= next_panel_update):
            stats.update_panel(panel, args.episodes, task, done)
            next_panel_update = perf_counter() + .1
            if completed == args.episodes:
                world.sim.render()
        if finished.numel():
            restarting = min(unstarted, finished.numel())
            if restarting:
                obs = task.reset_lanes(finished[:restarting])
                unstarted -= restarting
    print(f"preview {args.step} | successes {successes}/{completed}", flush=True)
    if stats is not None and result is not None:
        result.update(stats.summary())
    return completed, successes


def ppo_update(policy, optimizer, rows, tail_value, args):
    obs, actions, old_lp, values, rewards, done, valid = map(torch.stack, zip(*rows))
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(tail_value)
    next_value = tail_value
    for t in reversed(range(len(rows))):
        cont = (~done[t]).float()
        delta = rewards[t] + args.gamma * cont * next_value - values[t]
        gae = torch.where(valid[t], delta + args.gamma * args.gae_lambda * cont * gae, 0.0)
        advantages[t] = gae
        next_value = values[t]
    returns = (advantages + values)[valid]
    x, a, lp, adv = obs[valid], actions[valid], old_lp[valid], advantages[valid]
    # A last partial batch may contain a single decision. Preserve its policy signal.
    if adv.numel() > 1:
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    for _ in range(args.epochs):
        for ix in torch.randperm(len(a), device=a.device).split(args.minibatch):
            logits, estimate = policy(x[ix])
            dist = Categorical(logits=logits)
            ratio = (dist.log_prob(a[ix]) - lp[ix]).exp()
            clipped = ratio.clamp(1 - args.clip, 1 + args.clip)
            actor = -torch.minimum(ratio * adv[ix], clipped * adv[ix]).mean()
            critic = 0.5 * (estimate - returns[ix]).square().mean()
            loss = actor + critic - args.entropy * dist.entropy().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()


def train(world, args, *, mastery=None):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    fee = getattr(args, "fee", False)
    combined_earthwork = args.step == "4A-6"
    records_deposit = args.stage == "dump" or combined_earthwork
    policy = WorksitePolicy(args.stage, fee=fee).to(device)
    start = load_unity(args.resume, policy) if args.resume else 0
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    parent = RUNS if args.step == "2-2" else WORKSITE_RUNS / args.step
    if args.simple_turn_test:
        parent = WORKSITE_RUNS / "2-2-simple-turn"
    if fee:
        parent = FEE_RUNS / args.step
        # At promotion some lanes may have started episodes that did not finish.
        # Their terrain seeds have already been used in this curriculum.
        world.next_material_episode = max(start, world.next_material_episode) if mastery is not None else start
    out = parent / (datetime.now().strftime("%Y%m%d-%H%M%S") + "_" + uuid4().hex[:8])
    out.mkdir(parents=True)
    task = make_task(world, args, out)
    phase_name = "heading_align" if fee and args.stage == "pivot" else STEPS[args.step][2]
    cfg = dict(
        vars(args),
        source_episodes=start,
        simulator="Isaac Lab 2.3.2 / Isaac Sim 5.1 PhysX",
        stage=f"{args.step} {args.stage}/{phase_name}",
        algorithm="synchronous clipped PPO",
        episode_scheduling="individual resets",
        physics_dt=0.02,
        decision_dt=task.decision_dt,
        terrain=("volume-conserving soil heightfield over rigid ground"
                 if args.stage in SOIL_STAGES else "rigid flat"),
        torch_version=str(torch.__version__),
    )
    if args.simple_turn_test:
        cfg["turn_test_rules"] = dict(
            heading_tolerance_deg=SIMPLE_TURN_TOLERANCE_DEG, continuous_stop_s=SIMPLE_TURN_STOP_SECONDS,
            requires_brake=True, max_horizontal_speed_m_s=SIMPLE_TURN_STOP_SPEED,
            max_abs_yaw_rate_deg_s=SIMPLE_TURN_STOP_YAW_RATE_DEG, success_reward=SIMPLE_TURN_SUCCESS_REWARD,
            teeth_contact_penalty_per_s=SIMPLE_TURN_TEETH_COST_PER_SECOND,
        )
    if fee:
        cfg.update(observations=policy.hidden.in_features, actions=policy.action_count, terrain=(
            "FEE height grid and physical rigid grains over a flat roadbed" if world.grain_count else "rigid flat"),
            material_seed=args.seed, first_material_episode=world.next_material_episode)
        (out / "fee-settings.json").write_text(json.dumps(world.settings, indent=2), encoding="utf-8")
        if args.stage == "pivot":
            cfg["heading_align_rules"] = dict(tolerance_deg=FEE_HEADING_TOLERANCE_DEG,
                                               target="live horizontal marker bearing from chassis",
                                               progress_reward="(previous_valid_abs_error - current_abs_error) / "
                                                               "max(initial_abs_error, tolerance_deg)",
                                               progress_scale=1.0, undefined_bearing="skip and keep last valid error",
                                               success_reward=1.0, required_hold_s=FEE_HEADING_HOLD_SECONDS)
        if records_deposit:
            from .soil_task import DUMP_SUCCESS_FRACTION, SCOOP_RETENTION_SECONDS
            cfg["dump_rules"] = dict(progress_reward="change in fraction of the reference A load retained in B",
                                     approach_reward="new closest horizontal blade-tip distance to the B footprint, "
                                                     "as a fraction of its initial value weighted by remaining A load fraction",
                                     approach_reward_max=task.dump_approach_scale,
                                     success_fraction=DUMP_SUCCESS_FRACTION,
                                     success_reward=task.dump_success_bonuses[1])
            if combined_earthwork:
                cfg["dump_rules"].update(qualified_min_load_m3=task.scoop_retention_min_m3,
                                         retention_seconds=SCOOP_RETENTION_SECONDS,
                                         actor="one trainable policy for the entire episode",
                                         episode_clock="continuous")
            else:
                cfg["dump_rules"]["handoff_min_load_m3"] = task.dump_handoff_min_m3
        if args.stage == "final":
            cfg["final_rules"] = dict(options=["move", "earthwork"], child_policies_frozen=True,
                                      map_side_m=64., zone_min_gap_m=world.settings["zone_min_gap_m"],
                                      success="at least 70% of the first qualifying A load remains in B")
    (out / "settings.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
    label = f"{args.step} simple turn" if args.simple_turn_test else args.step
    print(
        f"Isaac PPO {label} | {start} -> {start+args.episodes} | {args.envs} environments\n{out}", flush=True
    )
    target = start + args.episodes
    completed = start
    initial_count = min(args.envs, args.episodes)
    unstarted = args.episodes - initial_count
    next_save = start + args.save_every
    updates = 0
    with (out / "episodes.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        extra_columns = ()
        mound_columns = FEE_MOUND_METRICS if fee and args.stage in SOIL_STAGES else ()
        if args.stage in ("drive", "move"):
            extra_columns = ("initial_distance_m", "distance_m")
        elif getattr(task, "heading_align", False):
            extra_columns = ("heading_hold_s",)
        elif args.simple_turn_test:
            extra_columns = ("teeth_contact_s", "turn_stop_s")
        elif args.stage in SOIL_STAGES:
            extra_columns = SOIL_METRICS
            if fee and records_deposit:
                extra_columns += FEE_DUMP_METRICS
            if args.stage == "final":
                extra_columns += FINAL_METRICS
        writer.writerow(
            (
                "episode",
                "reward",
                "success",
                "end",
                "initial_bearing_deg",
                "bearing_error_deg",
                "pivot_supported_turn_deg",
                "elapsed_s",
                "updates",
            ) + extra_columns + (("material_seed", "material_episode", "soil_profile", "cohesion_pa", "phi_deg", "delta_rad",
                                  "peak_abs_boom_nm", "peak_abs_arm_nm", "peak_abs_bucket_nm", "peak_abs_swing_nm",
                                  "peak_blade_force_n", "yield_ticks", "grains_released") if fee else ()) + mound_columns
            + (("unit_weight_kn_m3",) if fee else ())
        )
        handle.flush()
        obs = task.reset(initial_count)
        rows = []
        run_started = perf_counter()
        sim_seconds = 0.0
        while completed < target:
            valid = getattr(task, "learning_mask", task.active).clone()
            if valid.any().item():
                with torch.no_grad():
                    policy_obs = torch.where(valid[:, None], obs, 0.0)
                    if not torch.isfinite(policy_obs).all():
                        raise RuntimeError("Non-finite observation from Isaac physics.")
                    logits, value = policy(policy_obs)
                    dist = Categorical(logits=logits)
                    action = dist.sample()
                    log_prob = dist.log_prob(action)
                    new_obs, reward, done = task.step(action)
                    rows.append((policy_obs, action, log_prob, value, reward, done, valid))
                if not torch.isfinite(reward[valid]).all():
                    raise RuntimeError("Non-finite worksite reward from Isaac physics.")
                obs = new_obs
            else:
                # Settling and a dump lane's frozen scoop preparation produce no learner decisions.
                obs, _, done = task.step(task.brake)
            sim_seconds += getattr(task, "last_step_duration", task.decision_dt)
            finished = done.nonzero().flatten()
            if finished.numel():
                # Copy all terminal metrics before any of these lanes starts a new episode.
                signals = [task.reward_sum, task.success, task.unstable, task.initial,
                           task.error, task.turn, task.time]
                if args.stage in ("drive", "move"):
                    signals.extend((task.initial_distance, task.distance))
                elif getattr(task, "heading_align", False):
                    signals.append(task.heading_hold_s)
                elif args.simple_turn_test:
                    signals.extend((task.teeth_contact_seconds, task.turn_stop_seconds))
                elif args.stage in SOIL_STAGES:
                    signals.append(task.end_codes)
                    signals.extend(getattr(task, name) for name in extra_columns)
                stats = torch.stack(signals, dim=1)[finished].tolist()
                if fee:
                    emitted = task.soil.spawned_count if world.grain_count else torch.zeros_like(world.yield_ticks)
                    mound_values = tuple(getattr(task.soil, name) for name in mound_columns)
                    load_stats = torch.column_stack((world.peak_torque_nm, world.peak_blade_n,
                                                     world.yield_ticks, emitted, *mound_values))
                    loads_by_lane = dict(zip(finished.tolist(), load_stats[finished].tolist()))
                for lane, (reward_sum, success, unstable, initial, error, turn, elapsed, *extra) in zip(finished.tolist(), stats):
                    completed += 1
                    reason = task.success_reason if success else ("unstable" if unstable else "timeout")
                    if args.stage in SOIL_STAGES:
                        code, *extra = extra
                        reason = task.end_names[int(code)]
                        if mastery is not None:
                            mastery.record(completed, success, extra[SOIL_METRICS.index("phase_score")])
                    if fee:
                        material = world.materials[lane]
                        extra.extend((args.seed, world.material_episodes[lane], material.profile,
                                      material.cohesion_pa, material.friction_deg, material.interface_friction_rad))
                        loads = loads_by_lane[lane]
                        extra.extend((*loads[:5], int(loads[5]), int(loads[6]), *loads[7:]))
                        extra.append(material.density_kg_m3 * world.settings["gravity_m_s2"] / 1000.)
                    writer.writerow((completed, reward_sum, int(success), reason, initial, error,
                                     turn, elapsed, updates, *extra))
                handle.flush()
                mean_reward = sum(row[0] for row in stats) / len(stats)
                setup_summary = ""
                if records_deposit:
                    loaded = task.start_dump_load_m3[finished].count_nonzero().item()
                    load_label = "qualified loads" if combined_earthwork else "scoop handoffs"
                    setup_summary = f" | {load_label} {loaded}/{len(stats)}"
                if mastery is not None:
                    setup_summary = (f" | {args.step} full-score successes "
                                     f"{mastery.full_score_successes}/{len(mastery.window)} "
                                     f"(need {mastery.required_successes}/{mastery.window_size})")
                print(f"episodes {completed}/{target} | reward {mean_reward:+.3f}{setup_summary}", flush=True)
                restarting = min(unstarted, len(stats))
                if restarting and not (mastery is not None and mastery.passed):
                    obs = task.reset_lanes(finished[:restarting])
                    unstarted -= restarting

            phase_done = completed == target or (mastery is not None and mastery.passed)
            if len(rows) >= args.rollout or (phase_done and rows):
                with torch.no_grad():
                    learning = getattr(task, "learning_mask", task.active)
                    _, tail = policy(torch.where(learning[:, None], obs, 0.0))
                ppo_update(policy, optimizer, rows, tail, args)
                rows.clear()
                updates += 1

            if completed >= next_save or phase_done:
                # Several milestones can fall in the same physics decision and share a policy.
                milestones = list(range(next_save, completed + 1, args.save_every))
                if milestones:
                    next_save = milestones[-1] + args.save_every
                if phase_done and (not milestones or milestones[-1] != completed):
                    milestones.append(completed)
                for episode in milestones:
                    save_unity(out / "checkpoints" / f"episode-{episode}" / "policy.bin", policy, episode)
                save_unity(out / "policy.bin", policy, milestones[-1])
                wall_seconds = perf_counter() - run_started
                print(f"episode speed {sim_seconds / wall_seconds:.2f}x | "
                      f"sim {sim_seconds:.2f}s / wall {wall_seconds:.2f}s | "
                      f"{(completed - start) / wall_seconds:.2f} episodes/s", flush=True)
            if phase_done:
                break
    print(f"Unity preview policy: {out / 'policy.bin'}", flush=True)
    return out


def train_curriculum(world, args):
    """Warm-start each subsequent scoop phase from the preceding phase's final PPO export."""
    stages = []
    manifest = None
    source = args.resume
    for phase in range(args.phase, 6):
        step = f"4A-{phase}"
        phase_args = argparse.Namespace(**vars(args))
        phase_args.step, phase_args.phase, phase_args.resume = step, phase, source
        mastery = ScoopMastery()
        out = train(world, phase_args, mastery=mastery)
        source = out / "policy.bin"
        stages.append(dict(step=step, run_dir=str(out), episodes_added=mastery.episodes_added,
                           start_episode=mastery.end_episode - mastery.episodes_added,
                           end_episode=mastery.end_episode, threshold_episode=mastery.threshold_episode,
                           passed=mastery.passed, full_score_successes=mastery.full_score_successes,
                           window_episodes=len(mastery.window)))
        if manifest is None:
            manifest = out / "curriculum.json"
        status = "episode_limit" if not mastery.passed else ("mastered" if phase == 5 else "advancing")
        report = dict(start_step=args.step, window_size=mastery.window_size,
                      required_successes=mastery.required_successes, episode_limit_per_stage=args.episodes,
                      status=status, stages=stages)
        pending = manifest.with_suffix(".tmp")
        pending.write_text(json.dumps(report, indent=2), encoding="utf-8")
        pending.replace(manifest)
        print(f"{step} | {status} | full-score successes {mastery.full_score_successes}/{len(mastery.window)}"
              f" | policy {source}", flush=True)
        if status != "advancing":
            return dict(mode="train", run_dir=str(out), episodes_added=sum(s["episodes_added"] for s in stages),
                        curriculum_file=str(manifest), stop_reason=status)
        # Keep the Isaac scene. Release the previous task's terrain tensors before creating the next.
        world.task = None


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", action="store_true", help="Watch the live training scene in Isaac Sim")
    parser.add_argument("--time-scale", type=float, help="Target simulated seconds per wall second (fixed physics step)")
    parser.add_argument("--envs", type=int, default=2)
    parser.add_argument("--episodes", type=int, default=1000, help="Additional episodes (per-stage cap with --auto-advance)")
    parser.add_argument("--step", choices=STEPS,
                        help="Worksite phase (default FEE 2-1, legacy 2-2). FEE dump uses 4B-1.")
    parser.add_argument("--fee", action="store_true", help="Use the FEE soil, 165-input sensors and track turns.")
    parser.add_argument("--auto-advance", action="store_true",
                        help="Train FEE scoop phases through 4A-5, advancing at 96 full-score successes in the last 100.")
    parser.add_argument("--fee-settings", type=Path, help="Explicit FEE JSON settings or soil override")
    parser.add_argument("--preview-soil", nargs=3, type=float,
                        metavar=("UNIT_WEIGHT_KN_M3", "COHESION_KPA", "FRICTION_DEG"),
                        help="Hold these three soil properties fixed throughout FEE excavation playback")
    parser.add_argument("--grains", type=int, default=32, help="Physical grain slots per digging environment")
    parser.add_argument("--receipt", type=Path, help="Write completed run information for an enclosing notebook.")
    parser.add_argument("--simple-turn-test", action="store_true",
                        help="2-2 experiment: reward an aligned two-second stop and charge for teeth contact")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path, help="Warm-start training with a same-stage Unity .bin")
    mode.add_argument("--preview", type=Path, help="Play a Unity .bin greedily without training or saving")
    parser.add_argument("--drive-policy", type=Path, help="Frozen drive child for 3-1")
    parser.add_argument("--pivot-policy", type=Path, help="Frozen pivot child for 3-1")
    parser.add_argument("--scoop-policy", type=Path, help="Frozen 4A scoop policy that prepares a load for 4B")
    parser.add_argument("--move-policy", type=Path, help="Frozen 3-1 navigation policy for 5-1")
    parser.add_argument("--dump-policy", type=Path, help="Frozen 4B-1 dump policy for 5-1")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--goal", help="Pivot turn/land: medium, near, native, unity (baseline), or signed degrees")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--rollout", type=int, default=32)
    parser.add_argument("--minibatch", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--entropy", type=float, default=0.01)
    args = parser.parse_args(argv)
    if args.step is None:
        args.step = "2-1" if args.fee else "2-2"
    if args.fee and args.step in ("2-2", "2-3"):
        parser.error("FEE pivot uses a single step: --step 2-1 (heading_align).")
    if args.fee and args.step == "4B-2":
        parser.error("FEE dump uses --step 4B-1. Existing FEE dump policies can be used with this step.")
    if args.step == "5-1" and not args.fee:
        parser.error("Step 5-1 requires --fee.")
    if args.step == "4A-6" and not args.fee:
        parser.error("Step 4A-6 requires --fee.")
    if args.receipt and args.receipt.exists():
        parser.error(f"Receipt already exists: {args.receipt}")
    if args.fee_settings and not args.fee:
        parser.error("--fee-settings requires --fee")
    if args.fee and (args.step.startswith("4") or args.step == "5-1") and args.grains < 18:
        parser.error("A 75 L bucket needs at least 18 grain slots at r=0.1 m")
    args.stage, args.phase, _ = STEPS[args.step]
    soil_preview = args.fee and args.preview is not None and args.stage in SOIL_STAGES
    if args.preview_soil is not None and not soil_preview:
        parser.error("--preview-soil requires --fee --preview in an earthwork stage")
    if soil_preview:
        if args.preview_soil is None:
            args.preview_soil = (19., 30., 30.)
        unit_weight, cohesion, friction = args.preview_soil
        if not (all(math.isfinite(v) for v in args.preview_soil)
                and unit_weight > 0 and cohesion >= 0 and 0 <= friction < 90):
            parser.error("Preview soil needs finite unit weight > 0 kN/m³, cohesion >= 0 kPa and friction in [0, 90) degrees")
    if args.auto_advance and (not args.fee or args.stage != "scoop" or args.phase > 5 or args.preview):
        parser.error("--auto-advance requires FEE 4A-1 through 4A-5 in training mode")
    if args.simple_turn_test and args.step != "2-2":
        parser.error("--simple-turn-test applies only to step 2-2")
    fee_heading = args.fee and args.stage == "pivot"
    pivot_goal = fee_heading or args.step in ("2-2", "2-3")
    if not pivot_goal and args.goal not in (None, "unity"):
        parser.error("--goal applies to FEE pivot 2-1 or legacy pivot 2-2/2-3")
    if args.goal is None:
        args.goal = "native" if fee_heading else ("medium" if pivot_goal else "unity")
    required = CHILDREN.get(args.stage, ())
    replaced = set()
    if args.stage == "final":
        if args.move_policy is not None:
            replaced.update(CHILDREN["move"])
        if args.dump_policy is not None:
            replaced.update(CHILDREN["dump"])
    source = args.preview or args.resume
    explicit_fee_settings = args.fee_settings is not None
    if args.fee and source and args.fee_settings is None:
        run = policy_run(source)
        if (run / "fee-settings.json").is_file():
            args.fee_settings = run / "fee-settings.json"
    args.fee_refresh_motion = bool(args.fee and args.resume and not args.preview and not explicit_fee_settings)
    if (args.fee and args.stage in ("scoop", "dump") and not explicit_fee_settings
            and (args.preview is None or args.fee_settings is None)):
        from Experiments.WorksiteFEE.fee_model import TRAINING_SOIL_PRESET
        args.fee_training_preset = TRAINING_SOIL_PRESET
    if source and required:
        folder = policy_run(source)
        for child in required:
            field = child + "_policy"
            bundled = folder / "children" / child / "policy.bin"
            if child not in replaced and not getattr(args, field) and bundled.is_file():
                setattr(args, field, bundled)
    if args.stage == "final":
        for parent, children in (("move", ("drive", "pivot")), ("dump", ("scoop",))):
            policy = getattr(args, parent + "_policy")
            if policy is not None:
                folder = policy_run(policy)
                for child in children:
                    field = child + "_policy"
                    bundled = folder / "children" / child / "policy.bin"
                    if not getattr(args, field) and bundled.is_file():
                        setattr(args, field, bundled)
        if args.fee_settings is None and args.dump_policy:
            archived = policy_run(args.dump_policy) / "fee-settings.json"
            if not archived.is_file():
                parser.error("5-1 needs the 4B-1 run's fee-settings.json or an explicit --fee-settings.")
            args.fee_settings = archived
            args.fee_refresh_motion = args.preview is None
    for child in ("drive", "pivot", "scoop", "move", "dump"):
        supplied = getattr(args, child + "_policy")
        if child in required and not supplied:
            parser.error(f"Step {args.step} needs --{child}-policy or the saved children/{child}/policy.bin")
        if child not in required and supplied:
            parser.error(f"--{child}-policy does not apply to step {args.step}")
    if args.time_scale is not None and not (math.isfinite(args.time_scale) and args.time_scale > 0):
        parser.error("--time-scale must be finite and positive")
    if min(args.envs, args.episodes, args.save_every, args.rollout, args.minibatch, args.epochs) < 1:
        parser.error("Counts must be positive.")
    if not (
        math.isfinite(args.seconds)
        and args.seconds >= 0.2
        and math.isfinite(args.lr)
        and args.lr > 0
        and 0 < args.clip < 1
        and 0 <= args.gamma <= 1
        and 0 <= args.gae_lambda <= 1
        and math.isfinite(args.entropy)
        and args.entropy >= 0
    ):
        parser.error("Invalid PPO settings or duration (minimum .2s).")
    if args.goal not in ("near", "medium", "native", "unity"):
        try:
            degrees = abs(float(args.goal))
            if not 0 <= degrees <= 180 or (not fee_heading and degrees <= 5):
                raise ValueError
        except ValueError:
            parser.error("FEE fixed headings must be within -180 to 180 degrees." if fee_heading else
                         "Fixed targets must be more than 5 and at most 180 degrees in magnitude.")
    for field, stage in (("resume", args.stage), ("preview", args.stage),
                         ("drive_policy", "drive"), ("pivot_policy", "pivot"), ("scoop_policy", "scoop"),
                         ("move_policy", "move"), ("dump_policy", "dump")):
        path = getattr(args, field)
        if path:
            path = path.expanduser().resolve()
            setattr(args, field, path)
            try:
                load_unity(path, WorksitePolicy(stage, fee=args.fee))
            except (ValueError, OSError) as exc:
                parser.error(f"--{field.replace('_', '-')}: {exc}")
    return args


@contextmanager
def viewer_experience(enabled):
    if not enabled:
        yield ""
        return
    import inspect
    from isaaclab.app import AppLauncher

    apps = Path(inspect.getfile(AppLauncher)).resolve().parents[4] / "apps"
    original = apps / "isaaclab.python.kit"
    profile = original.read_text(encoding="utf-8")
    # Lab 2.3.2 pins a GUI importer to 2.4.31; Sim 5.1 on Windows ships 2.4.30.
    # The pivot uses generated USD. Let Kit resolve the installed importer.
    pinned = '"isaacsim.asset.importer.urdf" = {version = "2.4.31", exact = true}'
    # Kit's RTX texture cache cannot create its settings file under some Windows
    # user profiles. Keep this renderer's files alongside our training outputs.
    cache = ROOT / "UserSettings" / "IsaacPivot" / "texture-cache"
    cache.mkdir(parents=True, exist_ok=True)
    setting = "rtx-transient.resourcemanager.localTextureCachePath = " + json.dumps(cache.as_posix())
    profile = profile.replace("[settings]", "[settings]\n" + setting, 1)
    if sys.platform == "win32":
        # Use Kit's native Windows graphics backend for the desktop viewport.
        profile = profile.replace("vulkan = true", "vulkan = false", 1)
    # This standalone world has no registered Gym tasks or imitation learning
    # dependencies. Avoid loading their separate HDF5 DLLs into the viewer.
    # The optional RL integration also pulls in isaaclab_tasks transitively.
    for extension in ("isaaclab_tasks", "isaaclab_mimic", "isaaclab_rl"):
        profile = profile.replace(f'"{extension}" = {{order = 1000}}', "")
    with TemporaryDirectory(prefix="pivot_view_", dir=cache.parent) as folder:
        path = Path(folder) / original.name
        profile = profile.replace(pinned, '"isaacsim.asset.importer.urdf" = {}')
        path.write_text(profile.replace("${app}", apps.as_posix()), encoding="utf-8")
        yield str(path)


def main():
    args = arguments()
    if not torch.cuda.is_available() or torch.device(args.device).type != "cuda":
        sys.exit("This trainer needs CUDA-enabled PyTorch and an NVIDIA GPU.")
    from isaaclab.app import AppLauncher

    with viewer_experience(args.viewer) as experience:
        launcher = AppLauncher(headless=not args.viewer, device=args.device, experience=experience)
        world = None
        try:
            # Isaac physics extensions are only importable after the application starts.
            from .physics import IsaacPivotWorld

            if args.fee:
                from Experiments.WorksiteFEE.world import FeeWorld
                world = FeeWorld(args)
            else:
                world = IsaacPivotWorld(args.envs, device=args.device, viewer=args.viewer, time_scale=args.time_scale)
            if args.preview:
                receipt = dict(mode="preview")
                completed, successes = preview(world, args, result=receipt)
                receipt.update(completed=completed, successes=successes)
            elif args.auto_advance:
                receipt = train_curriculum(world, args)
            else:
                out = train(world, args)
                receipt = dict(mode="train", run_dir=str(out), episodes_added=args.episodes)
            if args.receipt:
                args.receipt.parent.mkdir(parents=True, exist_ok=True)
                args.receipt.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        except Exception:
            traceback.print_exc()
            raise
        finally:
            try:
                if world is not None:
                    world.close()
            finally:
                launcher.app.close()


if __name__ == "__main__":
    main()
