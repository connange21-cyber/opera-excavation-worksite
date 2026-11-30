"""Loads on the three structural links of the bucket, filtered to the rigid roadbed."""

from time import monotonic

import torch


class BucketGroundSensor:
    def __init__(self, world):
        # Every lane has its own static collider. PhysX pairs matching sensor and
        # filter paths one-to-one. A separate view per link avoids many-to-many filtering.
        ns = world.scene.env_regex_ns.replace(".*", "*")
        ground = ns + "/Ground/geometry/mesh"
        self.views = {}
        for link in ("teeth", "rear_shell", "side_shell"):
            view = world.sim.physics_sim_view.create_rigid_contact_view(
                ns + "/Excavator/" + link, [ground], max_contact_data_count=32 * world.count)
            if view.sensor_count != world.count or view.filter_count != 1:
                raise RuntimeError(f"Expected one {link}/roadbed pair per excavator.")
            self.views[link] = view

    def read(self, dt):
        forces = {}
        for name, view in self.views.items():
            normal = view.get_contact_force_matrix(dt)[:, 0]
            # Each pair owns a contiguous slice of the packed friction buffer. Sum on
            # device, including vertical friction if a link touches the edge of the slab.
            friction, _, counts, starts = view.get_friction_data(dt)
            starts = starts.reshape(-1).long()
            counts = counts.reshape(-1).long()
            starts = torch.where(counts > 0, starts, 0)
            prefix = torch.nn.functional.pad(friction.cumsum(0, dtype=torch.float64), (0, 0, 1, 0))
            tangential = (prefix[starts + counts] - prefix[starts]).to(normal.dtype)
            forces[name] = normal + tangential
        up = forces["teeth"][:, 2] + forces["rear_shell"][:, 2] + forces["side_shell"][:, 2]
        return forces["teeth"], up


class BucketLoadPanel:
    """Live readings for lane zero in the Isaac desktop viewer."""

    def __init__(self):
        import omni.ui as ui

        self.window = ui.Window("FEE bucket load", width=420, height=155)
        with self.window.frame:
            with ui.VStack(spacing=3):
                self.ground = ui.Label("Bucket / rigid ground (up): -- N")
                self.soil = ui.Label("Blade / soil model (up): -- N")
                self.boom = ui.Label("Boom target / actual: -- deg")
                self.wedge = ui.Label("Blade / surface: --")
                self.material = ui.Label("Soil / blade friction: --")
        self.next_update = 0.

    def update(self, world, readings):
        now = monotonic()
        if now < self.next_update or not self.window.visible:
            return
        self.next_update = now + .1
        native, modeled, target, actual = torch.stack((
            readings["bucket_ground_vertical_n"][0], readings["blade_model_vertical_n"][0],
            torch.rad2deg(world.targets[0, 0]), torch.rad2deg(world.snap["joint_position"][0, 0]),
        )).tolist()
        self.ground.text = f"Bucket / rigid ground (up): {native:,.0f} N"
        self.soil.text = f"Blade / soil model (up): {modeled:,.0f} N"
        self.boom.text = f"Boom target / actual: {target:.2f} / {actual:.2f} deg"
        contact = getattr(world, "fee_contact", None)
        if contact is None:
            return
        # In preview show the deepest engaged strip on the first excavator.
        depths = torch.where(contact.wedge_valid[0], contact.depth_m[0], 0.).reshape(-1)
        strip = depths.argmax()
        fields = (contact.rake_deg, contact.surface_slope_deg, *contact.factors, contact.failure_angle_deg)
        depth, rake, grade, ng, nc, nq, beta, delta = torch.stack(
            [depths[strip], *(f[0].reshape(-1)[strip] for f in fields), contact.interface_friction_rad[0]]).tolist()
        self.material.text = (f"Interface δ {delta:.4f} rad   Failure β {beta:.1f}°" if depth > 0
                              else f"Interface δ {delta:.4f} rad   Failure β --")
        self.wedge.text = (f"Rake {rake:.1f}°   Grade {grade:+.1f}°   Nγ {ng:.2f}   Nc {nc:.2f}   Nq {nq:.2f}"
                           if depth > 0 else "Blade / surface: --")
