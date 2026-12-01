"""Compare a live Isaac PhysX lane with the saved Unity prefab, with no policy or training."""

import math


def verify(world):
    import torch
    from .asset_model import MASSES, FORCE_LIMITS, SPRINGS, DAMPERS, LIMITS_DEG, WHEELS

    view, ids = world.robot.root_physx_view, world.joints
    for reading, expected in (
        (view.get_dof_max_forces(), FORCE_LIMITS),
        (view.get_dof_stiffnesses(), SPRINGS),
        (view.get_dof_dampings(), DAMPERS),
    ):
        torch.testing.assert_close(reading[0, ids].cpu(), torch.tensor(expected))
    limits = view.get_dof_limits()[0, ids[:3]].cpu().rad2deg()
    torch.testing.assert_close(limits, torch.tensor(LIMITS_DEG))
    masses = dict(zip(world.robot.body_names, view.get_masses()[0].cpu().double().tolist(), strict=True))
    lower = masses["base"] + sum(masses[n] + masses["carrier_" + n] for n in WHEELS)
    bucket = sum(masses[n] for n in ("bucket", "teeth", "rear_shell", "side_shell"))
    for actual, expected in ((lower, MASSES["zx120"] + MASSES["base_link"]),
                             (bucket, MASSES["bucket_link"] + MASSES["bucket_inner"] + MASSES["bucket_end_link"]),
                             (masses["boom"], MASSES["boom_link"]), (masses["arm"], MASSES["arm_link"]),
                             (masses["upper"], MASSES["body_link"]), (sum(masses.values()), sum(MASSES.values()))):
        if not math.isclose(actual, expected, abs_tol=.01):
            raise RuntimeError(f"Unity/Isaac mass differs: {expected} vs {actual} kg")
    state = world.step([2], duration=.1)
    if not torch.isfinite(state["joint_position"]).all():
        raise RuntimeError("Non-finite joint positions after boom actuation.")
    print(f"ZX120_GPU_PARITY_PASS lower_kg={lower:.3f} total_kg={sum(masses.values()):.3f} "
          f"drive_limit_nm={view.get_dof_max_forces()[0, ids].tolist()}", flush=True)


def main():
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, device="cuda:0").app
    world = None
    try:
        from .physics import IsaacPivotWorld

        world = IsaacPivotWorld(1)
        verify(world)
    finally:
        if world is not None:
            world.close()
        app.close(wait_for_replicator=False)


if __name__ == "__main__":
    main()
