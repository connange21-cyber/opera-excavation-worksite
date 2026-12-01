"""Paired fixed-motion tests of FEE fracture and the bucket-teeth load cell in GPU PhysX."""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import traceback
from uuid import uuid4

import numpy as np
import torch

from Experiments.IsaacPivot.grain_demo import RADIUS, SoilDisplay
from Experiments.IsaacPivot.asset_model import SPRINGS, DAMPERS, FORCE_LIMITS
from Experiments.IsaacPivot.grain_soil import GrainSoil
from Experiments.IsaacPivot.granular_bucket import from_bucket_local, inside_bucket, spawn_at_mouth, to_bucket_local
from Experiments.IsaacPivot.train import viewer_experience
from .rig import apply_blade_force, read_instruments, setup_instruments, SoilBladeContact, state_tail
from .fee_model import cutting_force_n, load_settings, reaction_components, sample_soil
from .grain_support import GrainMassProperties


RUNS = Path(__file__).resolve().parents[2] / "UserSettings/WorksiteFEE/verification"
INITIAL = [[-50., 110., 78., 0.]]


def calibrate(world):
    """Apply known independent test loads in air, and press the teeth on the real PhysX floor."""
    world.reset(yaw_deg=[0.], joints_deg=INITIAL)
    world.step([0], 1.)
    samples = []
    for load in ((0., 0., 0.), (1300., -500., 0.), (0., 0., 3000.), (0., 0., 0.)):
        expected = world.tip_local.new_tensor([load])
        read = []
        for _ in range(12):
            apply_blade_force(world, expected)
            world.step([0], world.dt)
            sample = read_instruments(world)
            read.append(sample["blade_measured_force_w"][0].tolist())
        actual = np.median(read[-6:], axis=0)
        samples.append(dict(reference_w_n=load, measured_w_n=actual.tolist(),
                            error_n=float(np.linalg.norm(actual - load)),
                            native_contact_w_n=sample["blade_native_force_w"][0].tolist(),
                            joint_torque_nm=sample["joint_torque_nm"][0].tolist()))
    world.reset(yaw_deg=[0.], joints_deg=[[-56., 95., 0., 0.]])
    peak_z, floor_measure = 0., {}
    for tick in range(160):
        world.step([2 if tick < 75 else 0], world.dt)
        instrument = read_instruments(world)
        z = float(instrument["blade_native_force_w"][0, 2])
        if z > peak_z:
            peak_z = z
            floor_measure = dict(native_w_n=instrument["blade_native_force_w"][0].tolist(),
                                 measured_w_n=instrument["blade_measured_force_w"][0].tolist())
    print("SENSOR CHECK", json.dumps(dict(air=samples, floor=floor_measure)), flush=True)
    floor_match = floor_measure and abs(floor_measure["measured_w_n"][2] - peak_z) <= .06 * peak_z + 40.
    ok = max(s["error_n"] for s in samples) < 50. and peak_z > 500. and bool(floor_match)
    # Independently reconstruct the signed implicit boom drive at the post-solve
    # pose. Use a static hold so dynamic solver integration and force saturation
    # are not confused with a sign or unit error in the reported joint moment.
    world.reset(yaw_deg=[0.], joints_deg=INITIAL)
    world.step([0], 2.)
    torque_cases = []
    for force_z in (0., 3000.):
        pairs = []
        for i in range(60):
            apply_blade_force(world, world.tip_local.new_tensor([[0., 0., force_z]]))
            snap = world.step([0], world.dt)
            if i >= 40:
                q, vel = snap["joint_position"][0, 0], snap["joint_velocity"][0, 0]
                predicted = (SPRINGS[0]*(world.targets[0, 0]-q) - DAMPERS[0]*vel).clamp(-FORCE_LIMITS[0], FORCE_LIMITS[0])
                pairs.append([predicted.item(), read_instruments(world)["joint_torque_nm"][0, 0].item()])
        ref, sensor = np.median(pairs, axis=0).tolist()
        torque_cases.append(dict(blade_force_z_n=force_z, hold_pd_nm=ref, solver_boom_nm=sensor))
    torque_ok = all(abs(p["hold_pd_nm"]-p["solver_boom_nm"]) < .15 * abs(p["hold_pd_nm"]) for p in torque_cases)
    print("BOOM DRIVE", torque_cases, flush=True)
    return dict(verified=ok and torque_ok, air=samples, native_floor=floor_measure, boom_hold=torque_cases)


def material_trial(world, settings, material, csv_path):
    world.reset(yaw_deg=[0.], joints_deg=INITIAL)
    soil = GrainSoil((3.55, -.16), (2.34, 3.73), mound_height=1., radius=RADIUS)
    area = soil.cell_size**2
    volume = float(soil.height.sum()*area)
    pool = world.grains
    contact = SoilBladeContact(world, settings)
    contact.reset([0], [material])
    world.show_soil(SoilDisplay(soil), world.tip_local.new_tensor([[*soil.cut_center, 0.]]),
                    world.tip_local.new_tensor([[*soil.fill_center, 0.]]))
    local_sites = spawn_at_mouth(world.tip_local.new_tensor([0., -.21, .21]), RADIUS)
    prev = world.snap["tip_position"][0].tolist()
    max_measured, max_threshold = 0., 0.
    trials, failed_ticks, resisted_ticks, max_held = 0, 0, 0, 0
    calib_errors = []
    release_events = []
    motion = (("ready", 0, 1.), ("cut", 2, .90), ("curl", 6, 1.26),
              ("hold", 0, .8), ("lift", 1, 1.20), ("carry", 0, 1.2))
    tick = 0
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["tick", "phase", "tip_x_m", "tip_y_m", "tip_z_m", "depth_m",
                         "trial_horizontal_n", "fee_horizontal_limit_n", "yielding", "grains_emitted", "grains_inside",
                         "model_fx_n", "model_fy_n", "model_fz_n", "measured_fx_n", "measured_fy_n", "measured_fz_n",
                         "native_fx_n", "native_fy_n", "native_fz_n", "boom_nm", "arm_nm", "bucket_nm", "swing_nm",
                         "rake_deg", "surface_slope_deg", "failure_angle_deg", "n_gamma", "n_c", "n_q"])
        for phase, action, seconds in motion:
            for _ in range(round(seconds/world.dt)):
                snap = world.snap
                tip = snap["tip_position"][0].tolist()
                surface, gradient = soil.surface_height_and_gradient(tip)
                depth = max(0., surface - tip[2])
                gate = bool(contact.before_step(world.tip_local.new_tensor([depth]),
                            surface_gradient=world.tip_local.new_tensor(gradient).unsqueeze(0))[0])
                pos, quat = snap["bucket_position"][0], snap["bucket_quat"][0]
                sites = from_bucket_local(local_sites, pos, quat)
                site_xyz = sites.cpu().numpy()
                in_soil = np.array([p[2]-RADIUS <= soil.surface_height(p) for p in site_xyz])
                free = torch.from_numpy(in_soil).to(world.device) & (sites[:, 2] >= RADIUS + .01)
                if pool.active.any():
                    free &= torch.cdist(sites, pool.positions()[pool.active]).amin(dim=1) >= 2*RADIUS + .004
                slots = torch.where(free)[0]
                eligible = pool.free_count if gate and slots.numel() else 0
                released = soil.cut(prev, tip, quat.tolist(), eligible)
                for g in released:
                    location = sites[slots[len(release_events) % len(slots)]]
                    idx = pool.spawn(location)
                    if idx is None or not gate:
                        raise RuntimeError("Terrain debited without a released grain on a yielding tick.")
                    release_events.append(dict(tick=tick, grain_id=idx, volume_l=1000*g.volume_m3,
                                               trial_n=float(contact.trial_n[0]), threshold_n=float(contact.threshold_n[0])))
                prev = tip
                snap = world.step([action], world.dt)
                reading = read_instruments(world)
                local = to_bucket_local(pool.positions(), snap["bucket_position"][0], snap["bucket_quat"][0])
                inside = int((inside_bucket(local) & pool.active).sum().item())
                if phase == "carry" and snap["tip_position"][0, 2] > 1.1:
                    max_held = max(max_held, inside)
                raw, command = reading["blade_measured_force_w"][0], contact.force_w[0]
                native = reading["blade_native_force_w"][0]
                if depth > .001:
                    trials += 1
                    failed_ticks += int(gate)
                    resisted_ticks += int(not gate and contact.trial_n[0] < contact.threshold_n[0])
                    max_threshold = max(max_threshold, float(contact.threshold_n[0]))
                    max_measured = max(max_measured, float(raw.norm()))
                    if native.norm() < 1 and command.norm() > 500:
                        calib_errors.append(float((raw-command).norm()/command.norm()))
                if not torch.isfinite(state_tail(world, reading)).all():
                    raise RuntimeError("A physical observation is non-finite.")
                writer.writerow([tick, phase, *tip, depth, float(contact.trial_n[0]), float(contact.threshold_n[0]),
                                 int(gate), len(released), inside, *command.tolist(), *raw.tolist(), *native.tolist(),
                                 *reading["joint_torque_nm"][0].tolist(),
                                 *(float(field[0]) for field in (contact.rake_deg, contact.surface_slope_deg,
                                                                  contact.failure_angle_deg, *contact.factors))])
                tick += 1
    debit = volume - float(soil.height.sum()*area)
    released_m3 = len(release_events)*soil.grain_volume_m3
    balanced = abs(debit - released_m3) < 1e-9
    report = dict(material=asdict(material), probes=trials, yielded_ticks=failed_ticks, intact_ticks=resisted_ticks,
                  grains=len(release_events), held_aloft=max_held, terrain_debit_l=debit*1000,
                  release_volume_l=released_m3*1000, grain_mass_kg=world.grain_mass, balanced=balanced,
                  max_fee_horizontal_n=max_threshold, max_measured_blade_n=max_measured,
                  median_relative_cell_error=float(np.median(calib_errors)) if calib_errors else None,
                  release_events=release_events, samples=csv_path.name)
    print("SOIL", material.profile, "yield ticks", failed_ticks, "intact ticks", resisted_ticks,
          "grains", len(release_events), "lifted", max_held, "peak blade load N", round(max_measured),
          "median force residual", report["median_relative_cell_error"], flush=True)
    return report


def test_soils(world, seed, output, settings):
    records = []
    fixed_probes = []
    clods = GrainMassProperties(world.scene["grains"]) if "unit_weight_kn_m3_range" in settings else None
    for p in settings["profiles"]:
        material = sample_soil(settings, seed, episode=0, profile=p["name"])
        if clods is not None:
            world.grain_mass = material.density_kg_m3 * 4 * np.pi * world.grain_radius**3 / 3
            clods.set_lanes([0], [world.grain_mass])
        records.append(material_trial(world, settings, material, output / f"soil-{len(records)+1}.csv"))
        capacity = cutting_force_n(settings, material, .15) * reaction_components(
            settings, interface_friction_rad=material.interface_friction_rad)[0]
        fixed_probes.append(dict(material=material.profile, depth_m=.15, reference_rake_deg=settings["rake_deg"],
                                 surface_slope_deg=0., applied_horizontal_n=7500.,
                                 fee_horizontal_limit_n=capacity, yields_at_fixed_load=7500. >= capacity))
    # Compare actual solves at the same time in the identical command program.
    # The independently evolved tips can be at different depths in the two trials.
    same_action = []
    if len(records) >= 2:
        order = sorted(range(len(records)), key=lambda i: fixed_probes[i]["fee_horizontal_limit_n"])
        loose, firm = (records[i] for i in (order[0], order[-1]))
        with (output/loose["samples"]).open() as low_file, (output/firm["samples"]).open() as high_file:
            for a, b in zip(csv.DictReader(low_file), csv.DictReader(high_file), strict=True):
                if a["yielding"] == "1" and b["yielding"] == "0" and float(b["depth_m"]) > .001:
                    same_action.append(dict(tick=int(a["tick"]), phase=a["phase"],
                                            loose_trial_n=float(a["trial_horizontal_n"]),
                                            loose_capacity_n=float(a["fee_horizontal_limit_n"]),
                                            firm_trial_n=float(b["trial_horizontal_n"]),
                                            firm_capacity_n=float(b["fee_horizontal_limit_n"])))
    ok = (len(records) >= 2 and max(r["grains"] for r in records) > min(r["grains"] for r in records)
          and any(r["held_aloft"] > 0 for r in records) and all(r["balanced"] and r["intact_ticks"] for r in records)
          and all(r["median_relative_cell_error"] is not None and r["median_relative_cell_error"] < .10 for r in records))
    return dict(settings=settings, soils=records, fixed_load_probes=fixed_probes,
                same_action_loose_yield_firm_intact_ticks=len(same_action),
                first_divergence=same_action[0] if same_action else None, verified=bool(ok and same_action))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--time-scale", type=float, default=None)
    p.add_argument("--calibration-only", action="store_true")
    p.add_argument("--fee-settings", type=Path, help="Alternative versioned material/geometry JSON.")
    p.add_argument("--output-dir", type=Path)
    args = p.parse_args()
    output = args.output_dir or RUNS / (datetime.now().strftime("%Y%m%d-%H%M%S") + "_" + uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics.json").exists():
        p.error(f"Earlier result in {output}")
    print(f"FEE verification output  {output}", flush=True)
    from isaaclab.app import AppLauncher

    with viewer_experience(args.viewer) as experience:
        app = AppLauncher(headless=not args.viewer, device="cuda:0", experience=experience).app
        world = None
        try:
            from Experiments.IsaacPivot.grain_world import GrainWorld
            settings = load_settings(args.fee_settings)
            grain_mass = settings["density_kg_m3"]*4*np.pi*RADIUS**3/3
            world = GrainWorld(grain_count=18, grain_mass=grain_mass, viewer=args.viewer, time_scale=args.time_scale)
            setup_instruments(world)
            calibration = calibrate(world)
            report = dict(seed=args.seed, calibration=calibration)
            if not args.calibration_only:
                report.update(test_soils(world, args.seed, output, settings))
            (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            if not calibration["verified"] or not report.get("verified", True):
                raise RuntimeError(f"Verification failed. Inspect {output / 'metrics.json'}")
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
