"""Replay two Unity manual 4A-2 strokes in the actual Isaac FEE soil environment.

Each invocation uses a fresh PhysX scene. The legacy switch selects the original
cutting and clod contact path. World coordinates are Isaac (forward, left, up).
"""
import argparse
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

import torch

from Experiments.IsaacPivot.asset_model import REAR
from Experiments.IsaacPivot.granular_bucket import inside_bucket, to_bucket_local
from Experiments.IsaacPivot.soil_task_model import CELL_AREA
from .fee_model import sample_soil
from .physical_soil import PhysicalSoil
from .rig import read_instruments


# Frozen Unity map draws, since Unity and PyTorch use different seed generators.
# Actions: 0 hold, 1/2 raise/lower boom, 3/4 arm, 5/6 open/curl bucket.
CASES = (
    dict(name="flat_outside_A", seed=1, yaw=89.520690, joints=[-45.836087,112.124503,48.663174,0],
         cut=(-3.170900,-.666835), fill=(-2.182341,3.323156), crest=(-3.312003,-.402872),
         mound_radius=.935443, mound_height=.839105, pit_radius=.946033, pit_depth=.995395,
         motion=((0,.8),(5,3.),(2,3.),(3,3.),(6,4.),(1,3.3),(0,2.))),
    dict(name="mound_A", seed=42, yaw=240.518328, joints=[-44.193747,111.407531,44.543928,0],
         cut=(-.548079,3.379087), fill=(1.710060,-3.287015), crest=(-.682342,3.445744),
         mound_radius=1.076961, mound_height=.694105, pit_radius=1.005235, pit_depth=.565893,
         motion=((0,.8),(5,.30),(2,.92),(1,.08),(4,.40),(6,1.10),(1,1.5),(0,1.1))),
)
# Separate from Unity's reference stroke. Same opening and tipping commands
# as the existing transport test, performed at the height reached at 6.20 s.
DISCHARGE = ((5, 4.76), (3, .72), (0, 6.))


class MeasuredSoil(PhysicalSoil):
    """Count actual terrain debits, including any recuts; settlement is counted separately."""

    def __init__(self, world):
        super().__init__(world)
        self.cut_total = torch.zeros_like(self.payload_m3)
        self.cut_in_a = torch.zeros_like(self.payload_m3)
        self.grain_writer = None

    def _write_slots(self, lanes, slots, positions=None):
        if self.grain_writer is not None and len(lanes):
            if positions is None:
                xyz = self.bodies.data.object_link_pos_w[lanes, slots] - self.origins[lanes]
                self.grain_samples(lanes, slots, xyz, "retire")
            else:
                self.grain_samples(lanes, slots, positions, "birth")
        super()._write_slots(lanes, slots, positions)

    def grain_samples(self, lanes, slots, xyz, event):
        """Trace birth and post-solve centres; positive mouth distance faces the cavity.

        XYZ is relative to the environment origin; bucket coordinates use its hinge frame.
        A centre must also clear the cheeks, teeth and back profile to count as inside.
        """
        snap = self.world.snap
        local = to_bucket_local(xyz, snap["bucket_position"][lanes], snap["bucket_quat"][lanes])
        tip = snap["tip_position"][lanes]
        samples = torch.cat((xyz, local, tip, inside_bucket(local)[:, None]), dim=1).tolist()
        rim_x, rim_z = REAR[0][0], -REAR[0][1]
        slope = -rim_z / (float(self.world.tip_local[0, 0]) - rim_x)
        for lane, slot, sample in zip(lanes.tolist(), slots.tolist(), samples):
            phase, action = self.steps[lane]
            if phase < 0:
                continue
            if event == "birth":
                self.grain_index[lane] += 1
                self.slot_ids[(lane,slot)] = self.grain_index[lane]
            grain = self.slot_ids[(lane, slot)]
            x, y, z, lx, ly, lz, tx, ty, tz, inside = sample
            gap = (lz-rim_z-slope*(lx-rim_x)) / math.sqrt(1+slope*slope)
            self.grain_writer.writerow([self.cases[lane]["name"], self.time_s, phase, action, grain, slot,
                                        event, x, y, z, lx, ly, lz, tx, ty, tz, gap, int(inside)])

    def _ledger(self, lanes, ix, iy, net, cut=None, incoming_a=None):
        if cut is not None:
            ax = self._grid_overlap(self.positions[ix, None], self.cut_center[lanes, 0])[:, 0].sum(1)
            ay = self._grid_overlap(self.positions[iy, None], self.cut_center[lanes, 1])[:, 0].sum(1)
            self.cut_total.index_add_(0, lanes, cut)
            self.cut_in_a.index_add_(0, lanes, cut * (ax * ay).clamp(0, 1))
        return super()._ledger(lanes, ix, iy, net, cut=cut, incoming_a=incoming_a)


def discharge_report(file, case, cutoff, final):
    with file.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["case"] == case]
    at_lift = [r for r in rows if float(r["time_s"]) == cutoff and r["inside"] == "1"]
    exits = []
    for start in at_lift:
        later = [r for r in rows if r["grain_id"] == start["grain_id"] and float(r["time_s"]) > cutoff]
        # Use the last exit: a grain can briefly cross the open rim and roll back in.
        last_inside = max((i for i, row in enumerate(later) if row["inside"] == "1"), default=-1)
        exited = later[last_inside+1:]
        exits.append(dict(grain_id=int(start["grain_id"]), start_z_m=float(start["world_z"]),
                          exit_s=float(exited[0]["time_s"]) if exited else None,
                          exit_z_m=float(exited[0]["world_z"]) if exited else None,
                          last_z_m=float(later[-1]["world_z"]) if later else None,
                          last_event=later[-1]["event"] if later else None))
    fell = all(g["exit_s"] is not None and g["last_z_m"] < g["start_z_m"] - .3 for g in exits)
    return dict(start_s=cutoff, stop_s=final["time_s"], actions=DISCHARGE,
                retained_count=len(exits), final_payload_l=final["payload_l"], grains=exits,
                verified=bool(exits) and fell and final["payload_l"] == 0.)


def run_trial(world, output, cases=CASES, grain_stream=None, check_discharge=False, record_discharge=False):
    ids = torch.arange(len(cases), device=world.device)
    def values(key):
        return world.tip_local.new_tensor([c[key] for c in cases])

    world.soil_enabled = True
    snap = world.reset(yaw_deg=values("yaw"), joints_deg=values("joints"))
    zero = [replace(sample_soil(world.settings, case["seed"]), profile="zero", cohesion_pa=0., friction_deg=0.)
            for case in cases]
    world.reset_soil_materials(ids, zero)
    world.materials[:] = zero
    soil = MeasuredSoil(world)
    if grain_stream is not None:
        soil.cases, soil.slot_ids, soil.grain_index = cases, {}, [0] * len(cases)
        soil.grain_writer = csv.writer(grain_stream)
        soil.grain_writer.writerow(["case","time_s","phase","action","grain_id","pool_slot","event",
                                    "world_x","world_y","world_z","bucket_x","bucket_y","bucket_z",
                                    "tip_x","tip_y","tip_z","mouth_signed_m","inside"])
    active = torch.ones_like(ids, dtype=torch.bool)
    world.task = SimpleNamespace(active=active, soil=soil)
    soil.reset(ids, *(values(k) for k in ("cut","fill","crest","mound_radius","mound_height","pit_radius","pit_depth")))
    initial = soil.height.clone()
    mound_l = (initial.clamp_min(0).sum((1, 2)) * CELL_AREA * 1000).tolist()
    peak_height_m = initial.amax((1, 2)).tolist()
    if world.viewer:
        targets = [torch.nn.functional.pad(values(k), (0,1)) for k in ("cut","fill")]
        world.show_soil(soil, *targets, reframe=True)

    plans = [[(phase, action) for phase, (action, seconds) in enumerate(c["motion"])
              for _ in range(round(seconds / world.dt))] for c in cases]
    reference_lengths = list(map(len, plans))
    if record_discharge or check_discharge:
        for case, plan in zip(cases, plans):
            if case["name"] == "mound_A":
                for phase, (action, seconds) in enumerate(DISCHARGE, start=len(case["motion"])):
                    plan.extend([(phase, action)] * round(seconds/world.dt))
    traces = [[] for _ in cases]
    for tick in range(max(map(len, plans))):
        active[:] = ids.new_tensor([tick < len(p) for p in plans], dtype=torch.bool)
        steps = [p[tick] if tick < len(p) else (-1, 0) for p in plans]
        old_tip = snap["tip_position"]
        snap = world.step(ids.new_tensor([a for _, a in steps]), duration=world.dt)
        if grain_stream is not None:
            soil.steps, soil.time_s = steps, round((tick+1)*world.dt, 5)
            lanes, slots = (soil.live & active[:, None]).nonzero(as_tuple=True)
            if len(lanes):
                xyz = soil.bodies.data.object_link_pos_w[lanes, slots] - soil.origins[lanes]
                soil.grain_samples(lanes, slots, xyz, "solve")
        soil.step(old_tip, snap["tip_position"], snap["joint_position"][:, 2], active, world.dt,
                  bucket_quat=snap["bucket_quat"])
        r = read_instruments(world)
        balance = (soil.height-initial).sum((1,2))*CELL_AREA + soil.live.sum(1)*soil.grain_volume + soil.escaped_m3
        fields = dict(bucket_ground_z_n=r["bucket_ground_vertical_n"], tooth_ground_z_n=r["blade_ground_force_w"][:,2],
                      model_z_n=r["blade_model_vertical_n"], boom_nm=r["joint_torque_nm"][:,0],
                      boom_target_deg=world.targets[:,0].rad2deg(), boom_actual_deg=snap["joint_position"][:,0].rad2deg(),
                      tip_x_m=snap["tip_position"][:,0], tip_y_m=snap["tip_position"][:,1],
                      tip_z_m=snap["tip_position"][:,2], surface_z_m=soil.surface_height(snap["tip_position"]),
                      cut_l=soil.cut_total*1000, cut_a_l=soil.cut_in_a*1000,
                      cut_outside_l=(soil.cut_total-soil.cut_in_a)*1000, payload_l=soil.payload_m3*1000,
                      grains=soil.spawned_count, yield_tick=world.yielded, balance_error_l=1000*balance)
        contact = world.fee_contact
        # Record one real contact per lane. A bank can engage an outer tooth while the centre stays dry.
        engaged_depth = torch.where(contact.wedge_valid, contact.depth_m, 0.)
        strip = engaged_depth.argmax(1) if engaged_depth.ndim == 2 else None
        for name, measurement in (("fee_depth_m", engaged_depth), ("rake_deg", contact.rake_deg),
                                  ("surface_slope_deg", contact.surface_slope_deg),
                                  ("failure_angle_deg", contact.failure_angle_deg),
                                  ("n_gamma", contact.factors[0]), ("n_c", contact.factors[1]),
                                  ("n_q", contact.factors[2])):
            fields[name] = measurement[ids, strip] if strip is not None else measurement
        fields["fee_horizontal_limit_n"] = contact.threshold_n
        fields["delta_rad"] = contact.interface_friction_rad
        if grain_stream is not None:
            fields.update(zip(("bucket_origin_x","bucket_origin_y","bucket_origin_z"),
                              snap["bucket_position"].unbind(-1)))
            fields.update(zip(("bucket_qw","bucket_qx","bucket_qy","bucket_qz"),
                              snap["bucket_quat"].unbind(-1)))
        samples = torch.stack(list(fields.values()), dim=1).tolist()
        for i, (phase, action) in enumerate(steps):
            if phase >= 0:
                traces[i].append(dict(case=cases[i]["name"], time_s=round((tick+1)*world.dt, 5), phase=phase,
                                      action=action, **dict(zip(fields, samples[i]))))

    with (output / "trace.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=traces[0][0].keys())
        writer.writeheader()
        for rows in traces:
            writer.writerows(rows)
    results = []
    for case, full_rows, length, initial_l, peak_m in zip(cases, traces, reference_lengths, mound_l, peak_height_m):
        rows = full_rows[:length]
        ending = rows[-1]
        forces = [r["bucket_ground_z_n"] for r in rows]
        in_contact = [force for force in forces if force > 1.]
        result = dict(case=case["name"], initial_mound_l=initial_l, initial_peak_m=peak_m,
                      **{k: ending[k] for k in ("cut_l","cut_a_l","cut_outside_l","payload_l","grains")},
                      peak_ground_n=max(forces), mean_ground_n=fmean(forces),
                      contact_ticks=len(in_contact), mean_contact_ground_n=fmean(in_contact) if in_contact else 0.,
                      peak_model_z_n=max(r["model_z_n"] for r in rows),
                      peak_payload_l=max(r["payload_l"] for r in rows),
                      max_balance_error_l=max(abs(r["balance_error_l"]) for r in rows))
        result["terrain_to_grains_error_l"] = result["cut_l"] - result["grains"] * soil.grain_volume * 1000
        results.append(result)
    report = dict(flat_cut_correction=world.flat_cut_correction, cohesion_pa=0., friction_deg=0.,
                  dt=world.dt, fixtures=cases, results=results)
    if record_discharge or check_discharge:
        grain_stream.flush()
        lane = next(i for i, c in enumerate(cases) if c["name"] == "mound_A")
        cutoff = traces[lane][reference_lengths[lane]-1]["time_s"]
        report["discharge"] = discharge_report(output/"grains.csv", cases[lane]["name"], cutoff, traces[lane][-1])
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)
    if any(abs(r["terrain_to_grains_error_l"]) > .02 or r["max_balance_error_l"] > .02 for r in results):
        raise RuntimeError(f"Terrain and clod volume do not balance. See {output}")
    if check_discharge and not report["discharge"]["verified"]:
        raise RuntimeError(f"The lifted clods did not all discharge and fall. See {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--legacy", action="store_true", help="Disable flat-ground correction for the reference stroke.")
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--trace-grains", action="store_true", help="Record new, moving and retiring clods in both frames.")
    parser.add_argument("--check-discharge", action="store_true",
                        help="Trace particles, then open and tip at height after the seed 42 reference endpoint.")
    parser.add_argument("--record-discharge", action="store_true",
                        help="Record the same dump for experiments, including trials with zero pickup.")
    parser.add_argument("--case", choices=[c["name"] for c in CASES],
                        help="Replay one fixture in lane zero. The default replays both original lanes.")
    parser.add_argument("--mound-height-scale", type=float, default=1.,
                        help="Multiply only the seed 42 mound height, keeping its footprint and the control sequence.")
    args = parser.parse_args()
    if not math.isfinite(args.mound_height_scale) or args.mound_height_scale <= 0:
        parser.error("--mound-height-scale must be positive and finite.")
    if args.mound_height_scale != 1. and args.case == "flat_outside_A":
        parser.error("--mound-height-scale applies to the seed 42 mound_A fixture.")
    replay_dump = args.check_discharge or args.record_discharge
    if replay_dump and args.case == "flat_outside_A":
        parser.error("Discharge requires the mound_A fixture.")
    cases = [dict(c, mound_height=c["mound_height"] * args.mound_height_scale) if c["name"] == "mound_A" else c
             for c in CASES if args.case is None or c["name"] == args.case]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any((args.output_dir / f).exists() for f in ("trace.csv","metrics.json","grains.csv")):
        parser.error("Choose a new output folder for this trial.")
    from isaaclab.app import AppLauncher
    from Experiments.IsaacPivot.train import viewer_experience

    with viewer_experience(args.viewer) as experience:
        app = AppLauncher(headless=not args.viewer, device="cuda:0", experience=experience).app
        world = None
        try:
            from .world import FeeWorld
            world = FeeWorld(SimpleNamespace(fee_settings=None, envs=len(cases), seed=42, stage="scoop", device="cuda:0",
                                             grains=32, viewer=args.viewer, time_scale=1. if args.viewer else None,
                                             flat_cut_correction=not args.legacy))
            if args.trace_grains or replay_dump:
                with (args.output_dir / "grains.csv").open("x", newline="", encoding="utf-8") as stream:
                    run_trial(world, args.output_dir, cases=cases, grain_stream=stream,
                              check_discharge=args.check_discharge, record_discharge=args.record_discharge)
            else:
                run_trial(world, args.output_dir, cases=cases)
        finally:
            if world is not None:
                world.close()
            app.close(wait_for_replicator=False)


if __name__ == "__main__":
    main()
