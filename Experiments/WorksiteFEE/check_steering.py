"""Run matched left and right actions and measure *chassis* yaw and drift in Isaac."""

from argparse import Namespace
import json
from pathlib import Path
import torch

from Experiments.IsaacPivot.observations import delta_angle, heading
from Experiments.IsaacPivot.policy import WorksitePolicy, save_unity


@torch.no_grad()
def write_heading_policy(path, *, brake=False):
    """Export a deterministic steering or stationary fixture for cross-engine heading checks."""
    policy = WorksitePolicy("pivot", fee=True)
    for parameter in policy.parameters():
        parameter.zero_()
    if brake:
        policy.output.bias[0] = 1.
    else:
        policy.hidden.weight[0, 2] = 1.
        policy.output.weight[27, 0] = -20.
        policy.output.weight[28, 0] = 20.
        policy.output.bias[27:29] = 1.
    return save_unity(path, policy, 0)


def check(world):
    snap = world.reset(yaw_deg=[0., 0.], joints_deg=[[-46., 114., 46., 0.]] * 2)
    hold = torch.zeros(2, dtype=torch.long, device=world.device)
    for _ in range(50):
        snap = world.step(hold)
    initial = heading(snap["base_quat"]).clone()
    start = snap["base_position"].clone()
    initial_swing = snap["joint_position"][:, 3].clone()
    actions = hold.new_tensor([27, 28])
    for _ in range(250):
        snap = world.step(actions)
    yaw = torch.rad2deg(delta_angle(heading(snap["base_quat"])-initial))
    swing = torch.rad2deg(delta_angle(snap["joint_position"][:, 3]-initial_swing))
    drift = (snap["base_position"][:, :2] - start[:, :2]).norm(dim=1)
    result = dict(seconds=250*world.dt, clockwise_chassis_deg=yaw.tolist(),
                  relative_upper_swing_deg=swing.tolist(), horizontal_drift_m=drift.tolist(),
                  verified=bool(yaw[0] < -20 and yaw[1] > 20 and (drift < 1.).all() and (swing.abs() < 3).all()))
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Run the paired physical steering check and save JSON")
    mode.add_argument("--write-heading-policy", type=Path, help="Write the scripted steering fixture for Unity/Isaac checks")
    mode.add_argument("--write-brake-policy", type=Path, help="Write a stationary fixture for heading dwell checks")
    args = parser.parse_args()
    if args.write_heading_policy or args.write_brake_policy:
        print(write_heading_policy(args.write_heading_policy or args.write_brake_policy,
                                   brake=args.write_brake_policy is not None))
        raise SystemExit(0)
    from isaaclab.app import AppLauncher
    launcher = AppLauncher(headless=True, device="cuda:0")
    world = None
    try:
        from .world import FeeWorld
        world = FeeWorld(Namespace(fee_settings=None, envs=2, seed=42, stage="pivot",
                                   device="cuda:0", viewer=False, time_scale=None))
        result = check(world)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(result, flush=True)
        if not result["verified"]:
            raise RuntimeError("Chassis steering check failed.")
    finally:
        if world is not None:
            world.close()
        launcher.app.close()
