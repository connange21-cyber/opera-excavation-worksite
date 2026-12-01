"""Exercise the actual batched training soil on a soft/firm pair with identical controls."""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import traceback
from types import SimpleNamespace
from uuid import uuid4

import torch

from Experiments.IsaacPivot.grain_demo import MOTION, SLEW_DEG
from Experiments.IsaacPivot.soil_task_model import CELL_AREA
from .fee_model import cutting_force_n, sample_soil
from .physical_soil import PhysicalSoil


def check(world, seed):
    lane = torch.arange(2, device=world.device)
    active = torch.ones(2, dtype=torch.bool, device=world.device)
    world.soil_enabled = True
    s = world.reset(joints_deg=[[-50., 110., 78., 0.]]*2, yaw_deg=[0.]*2)
    draws = [sample_soil(world.settings, seed, profile=p["name"]) for p in world.settings["profiles"]]
    draws.sort(key=lambda material: cutting_force_n(world.settings, material, .15))
    soils = [draws[0], draws[-1]]
    world.reset_soil_materials(lane, soils)
    cut = world.tip_local.new_tensor([[3.55, -.16]]).repeat(2, 1)
    fill = world.tip_local.new_tensor([[2.34, 3.73]]).repeat(2, 1)
    terrain = PhysicalSoil(world)
    world.task = SimpleNamespace(active=active, soil=terrain)
    terrain.reset(lane, cut, fill, cut, 1.1, 1., 1., .6)
    initial = terrain.height.clone()
    phantom = torch.zeros_like(lane)
    yields = torch.zeros_like(lane)
    afloat = torch.zeros_like(lane)
    ledger_error = world.tip_local.new_zeros((2,))
    history = []
    for phase, action, seconds in MOTION:
        for _ in range(round(seconds/world.dt)):
            old_tip = s["tip_position"]
            before = terrain.spawned_count.clone()
            s = world.step(lane.new_full((2,), action), duration=world.dt)
            terrain.step(old_tip, s["tip_position"], s["joint_position"][:, 2], active, world.dt,
                         bucket_quat=s["bucket_quat"])
            phantom += (terrain.spawned_count != before) & ~world.yielded
            yields += world.yielded
            if phase == "hold_aloft":
                held = (terrain.payload_m3 / terrain.grain_volume).round().long()
                afloat = torch.maximum(afloat, torch.where(s["tip_position"][:, 2] > 1.1, held, 0))
            balance = ((terrain.height - initial).sum((1, 2))*CELL_AREA
                       + terrain.live.sum(1)*terrain.grain_volume + terrain.escaped_m3)
            ledger_error = torch.maximum(ledger_error, balance.abs())
            if phase == "swing" and s["joint_position"][0, 3].rad2deg() >= SLEW_DEG:
                break
        history.append(dict(phase=phase, grains=terrain.spawned_count.tolist(),
                            payload_l=(terrain.payload_m3*1000).tolist(),
                            retained_a_in_b_l=(terrain.retained_a_in_b_m3*1000).tolist()))
        print(history[-1], flush=True)
    n = terrain.spawned_count.tolist()
    max_f = world.peak_blade_n.tolist()
    retained = terrain.retained_a_in_b_m3.tolist()
    protected = [field[0].clone() for field in (terrain.height, terrain.live, terrain.spawned_count)]
    terrain.reset(lane[1:], cut[1:], fill[1:], cut[1:], 1.1, 1., 1., .6)
    world.reset(lane[1:])
    preserved = all(torch.equal(field[0], old) for field, old in
                    zip((terrain.height, terrain.live, terrain.spawned_count), protected))
    ok = (n[0] > n[1] and afloat[0] > 0 and retained[0] > 0 and not phantom.any()
          and ledger_error.max() < 2e-5 and preserved and torch.isfinite(world.tail).all())
    return dict(seed=seed, profiles=[asdict(m) for m in soils], created=n, yield_ticks=yields.tolist(),
                max_carried_aloft=afloat.tolist(), retained_a_in_b_l=[v*1000 for v in retained],
                largest_balance_error_l=(ledger_error*1000).tolist(), ungated_releases=phantom.tolist(),
                peak_measured_blade_n=max_f, independent_lane_reset=preserved,
                verified=bool(ok), phases=history)


def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fee-settings", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    out = args.output or (Path(__file__).resolve().parents[2] / "UserSettings/WorksiteFEE/verification"
                          / f"soil-training-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        p.error("Choose a new output filename.")
    launcher = AppLauncher(headless=True, device="cuda:0")
    world = None
    try:
        from .world import FeeWorld
        world = FeeWorld(SimpleNamespace(fee_settings=args.fee_settings, envs=2, seed=args.seed, stage="scoop",
                                         device="cuda:0", grains=24, viewer=False, time_scale=None))
        report = check(world, args.seed)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("Training soil check", report["verified"], out, flush=True)
        if not report["verified"]:
            raise RuntimeError(f"Physical training soil check failed: {out}")
    except Exception:
        traceback.print_exc()
        raise
    finally:
        if world is not None:
            world.close()
        launcher.app.close(wait_for_replicator=False)


if __name__ == "__main__":
    main()
