"""Cut a mound, physically carry loose grains and tip them into B with one ZX120."""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import traceback
from uuid import uuid4

import numpy as np
import torch

from .grain_soil import GrainSoil
from .granular_bucket import from_bucket_local, inside_bucket, spawn_at_mouth, to_bucket_local
from .train import viewer_experience


RESULTS = Path(__file__).resolve().parents[2] / "UserSettings/IsaacWorksite/grain-tests"
RADIUS = 0.10
SLEW_DEG = 60.
# Commands are the same discrete joint commands used by the Isaac training world.
MOTION = (
    ("ready", 0, 1.0), ("cut", 2, .90), ("curl", 6, 1.26), ("finish_cut", 0, .8),
    ("raise", 1, 1.20), ("hold_aloft", 0, 2.), ("swing", 8, 13.),
    ("lower_over_b", 2, .52), ("before_dump", 0, 1.4),
    ("open", 5, 4.76), ("tip_forward", 3, .72), ("settle", 0, 6.),
)


class SoilDisplay:
    """The height mesh follows the source ledger. The visible payload is the set of rigid bodies."""

    def __init__(self, soil):
        self.soil = soil
        self.positions = torch.from_numpy(soil.positions)
        self.payload_m3 = (0.,)

    @property
    def height(self):
        return torch.from_numpy(self.soil.height).float().unsqueeze(0)


def run_round(world):
    snap = world.reset(yaw_deg=[0.], joints_deg=[[-50., 110., 78., 0.]])
    angle = math.radians(SLEW_DEG)
    a = (3.55, -.16)
    b = (4.4 * math.cos(angle) + .16 * math.sin(angle), 4.4 * math.sin(angle) - .16 * math.cos(angle))
    soil = GrainSoil(a, b, mound_height=1.0, radius=RADIUS)
    initial_m3 = soil.height.sum() * soil.cell_size**2
    world.show_soil(SoilDisplay(soil), world.tip_local.new_tensor([[*a, 0.]]),
                    world.tip_local.new_tensor([[*b, 0.]]))
    if world.viewer:
        origin = world.scene.env_origins[0]
        world.sim.set_camera_view(eye=(origin + origin.new_tensor([10., -5., 6.])).tolist(),
                                  target=(origin + origin.new_tensor([2.9, 1.8, 1.3])).tolist())
    pool = world.grains
    release_sites = spawn_at_mouth(world.tip_local.new_tensor([0., -.21, .21]), RADIUS)
    tip = snap["tip_position"][0].tolist()
    n = world.grain_count
    airborne_ticks = np.zeros(n, int)
    settled_ticks = np.zeros(n, int)
    held = np.zeros(n, bool)
    reached_b_in_bucket = np.zeros(n, bool)
    phases = {}
    release_records = []
    actions = torch.arange(9, device=world.device).reshape(9, 1)
    elapsed_ticks = 0
    for phase, action, seconds in MOTION:
        for _ in range(round(seconds / world.dt)):
            snap = world.step(actions[action], duration=world.dt)
            elapsed_ticks += 1
            previous, tip = tip, snap["tip_position"][0].tolist()
            pos, quat = snap["bucket_position"][0], snap["bucket_quat"][0]
            xyz = pool.positions()
            if phase in ("cut", "curl", "finish_cut"):
                sites = from_bucket_local(release_sites, pos, quat)
                filled_positions = xyz[pool.active]
                # Detach the clod where it overlaps the real source volume in the height grid.
                # An empty pocket at the lip must not produce clods suspended above the mound.
                site_xyz = sites.cpu().numpy()
                in_soil = np.array([p[2] - RADIUS <= soil.surface_height(p) for p in site_xyz], dtype=bool)
                free = (sites[:, 2] > RADIUS + .01) & torch.from_numpy(in_soil).to(world.device)
                if filled_positions.numel():
                    free &= torch.cdist(sites, filled_positions).amin(dim=1) >= 2 * RADIUS + .004
                candidates = torch.where(free)[0]
                count = pool.free_count if candidates.numel() else 0
                for grain in soil.cut(previous, tip, quat.tolist(), count):
                    index = int(candidates[len(release_records) % len(candidates)])
                    slot = pool.spawn(sites[index])
                    if slot is None:
                        raise RuntimeError("The grain pool changed during emission.")
                    release_records.append(dict(id=slot, time_s=round(elapsed_ticks * world.dt, 2),
                                                tip_xyz=grain.cut_position_xyz, spawn_xyz=sites[index].tolist(),
                                                volume_l=grain.volume_m3*1000, source_a_l=grain.source_a_m3*1000))
                xyz = pool.positions()
            local = to_bucket_local(xyz, pos, quat)
            inside = (inside_bucket(local) & pool.active).cpu().numpy()
            points = xyz.cpu().numpy()
            active = pool.active.cpu().numpy()
            if phase in ("hold_aloft", "swing", "lower_over_b", "before_dump"):
                # Above the highest original mound surface, continuously for at least 0.5 s.
                airborne_ticks = np.where(inside & (points[:, 2] > 1.0 + RADIUS), airborne_ticks+1, 0)
                held |= airborne_ticks * world.dt >= .5
            if phase == "before_dump":
                reached_b_in_bucket = held & inside & soil.inside_fill(points) & (airborne_ticks * world.dt >= .5)
            if phase in ("open", "tip_forward", "settle"):
                speed = pool.velocities().norm(dim=1).cpu().numpy()
                resting = (active & ~inside & soil.inside_fill(points) & (points[:, 2] >= RADIUS - .03)
                           & (points[:, 2] < RADIUS + .05) & (speed < .15))
                settled_ticks = np.where(resting, settled_ticks+1, 0)
            if phase == "swing" and snap["joint_position"][0, 3].item() >= angle:
                break
        phases[phase] = dict(sim_s=round(elapsed_ticks * world.dt, 2), tip_xyz=tip,
                             joints_deg=snap["joint_position"][0].rad2deg().tolist(),
                             released=int(active.sum()), inside=int(inside.sum()))
        print(f"{phase:12} t={elapsed_ticks * world.dt:5.2f}  tip={np.round(tip, 2)}  "
              f"released={active.sum()}  inside={inside.sum()}", flush=True)
    settled = reached_b_in_bucket & (settled_ticks * world.dt >= .5)
    terrain_debit = float(initial_m3 - soil.height.sum()*soil.cell_size**2)
    ledger_ok = math.isclose(terrain_debit, len(release_records)*soil.grain_volume_m3, abs_tol=1e-8)
    cut_from_a = math.isclose(soil.cut_m3, terrain_debit, abs_tol=1e-8)
    return dict(verified=bool(ledger_ok and cut_from_a and settled.any()), radius_m=RADIUS,
                grain_mass_kg=world.grain_mass, grain_l=soil.grain_volume_m3 * 1000,
                a_xy=a, b_xy=b, cut_a_l=soil.cut_m3*1000, terrain_debit_l=terrain_debit*1000,
                ledger_balanced=ledger_ok, released=len(release_records),
                held_aloft_ids=np.flatnonzero(held).tolist(),
                inside_before_dump=phases["before_dump"]["inside"],
                carried_over_b_ids=np.flatnonzero(reached_b_in_bucket).tolist(),
                tipped_out_ids=np.flatnonzero(reached_b_in_bucket & ~inside).tolist(),
                dumped_and_settled_in_b_ids=np.flatnonzero(settled).tolist(), inside_final=int(inside.sum()),
                final_active_xyz=points[active].tolist(), phases=phases, releases=release_records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--time-scale", type=float, default=None)
    p.add_argument("--output-dir", type=Path, help="New run folder reserved by the notebook.")
    args = p.parse_args()
    if args.rounds < 1 or (args.time_scale is not None and
                           (args.time_scale <= 0 or not math.isfinite(args.time_scale))):
        p.error("Expected positive rounds and speed.")
    from isaaclab.app import AppLauncher

    destination = args.output_dir or RESULTS / (datetime.now().strftime("%Y%m%d-%H%M%S") + "_" + uuid4().hex[:8])
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "metrics.json").exists():
        p.error(f"An earlier result already exists in {destination}.")
    print(f"Grain test output  {destination}", flush=True)
    with viewer_experience(args.viewer) as experience:
        app = AppLauncher(headless=not args.viewer, device="cuda:0", experience=experience).app
        world = None
        try:
            from .grain_world import GrainWorld
            world = GrainWorld(grain_count=18, grain_radius=RADIUS, viewer=args.viewer, time_scale=args.time_scale)
            rounds = []
            for number in range(1, args.rounds+1):
                result = run_round(world)
                rounds.append(result)
                (destination / "metrics.json").write_text(json.dumps(rounds, indent=2), encoding="utf-8")
                print(f"Round {number}: A cut {result['cut_a_l']:.1f} L, released {result['released']}, "
                      f"held aloft {len(result['held_aloft_ids'])}, tipped out {len(result['tipped_out_ids'])}, "
                      f"settled in B {len(result['dumped_and_settled_in_b_ids'])}, verified {result['verified']}",
                      flush=True)
            if not all(r["verified"] for r in rounds):
                raise RuntimeError(f"Physical transfer check failed. See {destination / 'metrics.json'}")
        except Exception:
            traceback.print_exc()
            raise
        finally:
            try:
                if world is not None:
                    world.close()
            finally:
                app.close(wait_for_replicator=False)


if __name__ == "__main__":
    main()
