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
                self.preview_frame = ui.Frame(height=0, visible=False)
                self.ground = ui.Label("Bucket / rigid ground (up): -- N")
                self.soil = ui.Label("Blade / soil model (up): -- N")
                self.boom = ui.Label("Boom target / actual: -- deg")
                self.wedge = ui.Label("Rake: --")
                self.material = ui.Label("Soil / blade friction: --")
        self.preview_rows = None
        self.next_update = 0.

    def _build_preview_table(self):
        import omni.ui as ui

        self.window.width = max(self.window.width, 510)
        self.window.height = max(self.window.height, 310)
        self.preview_frame.visible = True
        self.preview_rows = []
        with self.preview_frame:
            with ui.VStack(spacing=2, height=0):
                self.preview_progress = ui.Label("", height=20)
                with ui.HStack(height=18):
                    ui.Spacer(width=225)
                    ui.Label("Shown episode")
                    ui.Label("Completed mean")
                for title, hint in (
                    ("Mean blade reaction in contact (N)", "Force magnitude averaged over time while the blade touches the ground or soil grains. A dash means no contact was measured."),
                    ("Episode reward (points)", "Total reward for this episode and average return per completed episode."),
                    ("Excavation in A (L)", "Cumulative volume removed from inside cut zone A during the episode."),
                    ("Net fill in B (L)", "Change in terrain volume inside fill zone B since the episode began. Settled deposits increase this value and excavation in B decreases it."),
                ):
                    with ui.HStack(height=18):
                        ui.Label(title, width=225, tooltip=hint)
                        self.preview_rows.append((ui.Label("—"), ui.Label("—")))

    def update_preview(self, *, completed, target, mean_blade_n, mean_reward, mean_cut_a_l, mean_fill_b_l,
                       current_blade_n, current_reward, current_cut_a_l, current_fill_b_l):
        if self.preview_rows is None:
            self._build_preview_table()
        self.preview_progress.text = f"Policy preview    {completed:,} / {target:,} episodes complete"
        for (live, average), value, mean, fmt in zip(
            self.preview_rows, (current_blade_n, current_reward, current_cut_a_l, current_fill_b_l),
            (mean_blade_n, mean_reward, mean_cut_a_l, mean_fill_b_l), (",.1f", "+.3f", ",.2f", ",.2f"),
        ):
            live.text = "—" if value is None else format(value, fmt)
            average.text = "—" if mean is None else format(mean, fmt)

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
        reference = "level" if contact.horizontal_reference else "surface"
        self.wedge.text = (f"Rake ({reference}) {rake:.1f}°   Grade {grade:+.1f}°   Nγ {ng:.2f}   Nc {nc:.2f}   Nq {nq:.2f}"
                           if depth > 0 else f"Rake ({reference}): --")
