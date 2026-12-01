"""Stage 4/5 terrain ledger backed by real, per-environment PhysX clods.

Native soil occupies the height grid. Only a mobilized FEE cutting pass can
convert that material to a sphere. Live positions determine carried volume.
At rest on the mound or rigid roadbed, a loose clod merges at its actual XY.
The physical roadbed is flat even where the destination grid contains a pit.
"""
import math

import torch

from Experiments.IsaacPivot.granular_bucket import (
    from_bucket_local, inside_bucket, spawn_at_mouth, to_bucket_local, tooth_loading_sites,
)
from Experiments.IsaacPivot.asset_model import REAR, TOOTH_LATERAL_M
from Experiments.IsaacPivot.soil_task_model import CELL_AREA, CELL_SIZE_M, WorksiteSoil
from .grain_support import contact_wrench, surface_contact


class PhysicalSoil(WorksiteSoil):
    physical_grains = True

    def __init__(self, world):
        settings = getattr(world, "settings", {})
        super().__init__(world.count, world.device, zone_area_scale=settings.get("zone_area_scale", 1.),
                         zone_min_gap_m=settings.get("zone_min_gap_m", 0.),
                         mound_radius_scale=settings.get("mound_radius_scale", 1.),
                         pit_depth_scale=settings.get("pit_depth_scale", 1.), map_scale=getattr(world, "map_scale", 1))
        self.world = world
        self.initial_mound_height_m = torch.zeros_like(self.payload_m3)
        self.initial_mound_volume_m3 = torch.zeros_like(self.payload_m3)
        self.bodies = world.scene["grains"]
        self.origins = world.scene.env_origins
        self.radius = world.grain_radius
        self.grain_volume = 4 * math.pi * self.radius**3 / 3
        self._park = self.bodies.data.default_object_state.clone()
        self._park[:, :, :3] += self.origins[:, None, :]
        self.live = torch.zeros(self._park.shape[:2], dtype=torch.bool, device=world.device)
        self._source_a = torch.zeros_like(self.live, dtype=self.height.dtype)
        self._settled_s = torch.zeros_like(self._source_a)
        self._pending = self.height.new_zeros((world.count, 25))
        self._corner = torch.zeros((world.count, 2), dtype=torch.long, device=world.device)
        lateral = self.positions.new_tensor([0., -.21, .21])
        self._sites = spawn_at_mouth(lateral, self.radius).expand(world.count, -1, -1)
        self._site_seq = torch.zeros_like(self._corner[:, 0])
        self.spawned_count = torch.zeros_like(self._site_seq)
        if getattr(world, "flat_cut_correction", False):
            tooth_offsets = self.positions.new_tensor(TOOTH_LATERAL_M)
            self._loading_sites = tooth_loading_sites(tooth_offsets, self.radius).expand(world.count, -1, -1)
            # A rigid floor has one accessible layer. Store unseen movement per
            # face, so returning to a cell cannot replenish its commanded stroke.
            self._unseen_used = torch.zeros_like(self.height)
            self._failed_floor = torch.zeros_like(self.height)

    def reset(self, ids, cut_center, fill_center, mound_center, mound_radius, mound_height, pit_radius, pit_depth):
        super().reset(ids, cut_center, fill_center, mound_center, mound_radius, mound_height, pit_radius, pit_depth)
        self.initial_mound_height_m[ids] = torch.as_tensor(mound_height, device=self.height.device,
                                                          dtype=self.height.dtype).reshape(-1)
        self.initial_mound_volume_m3[ids] = self.height[ids].clamp_min(0).sum(dim=(1, 2)) * CELL_AREA
        self.bodies.write_object_state_to_sim(self._park[ids], env_ids=ids)
        for f in (self.live, self._source_a, self._settled_s, self._pending, self._site_seq, self.spawned_count):
            f[ids] = 0
        if getattr(self.world, "flat_cut_correction", False):
            self._unseen_used[ids] = 0
            self._failed_floor[ids] = 0

    def _write_slots(self, lanes, slots, positions=None):
        # The public collection API accepts a Cartesian product of lane and object IDs.
        # Group only the sparse birth/settlement events, never overwrite moving clods.
        for slot in slots.unique().tolist():
            selected = slots == slot
            env = lanes[selected]
            states = self._park[env, slot:slot+1].clone()
            if positions is not None:
                states[:, 0, :3] = positions[selected] + self.origins[env]
            self.bodies.write_object_state_to_sim(states, env_ids=env, object_ids=[slot])

    def _ledger(self, lanes, ix, iy, net, cut=None, incoming_a=None):
        """One update for each distinct (lane,cell). All volume arguments are in m³."""
        location = (lanes, ix, iy)
        x, y = self.positions[ix, None], self.positions[iy, None]
        ax = self._grid_overlap(x, self.cut_center[lanes, 0])[:, 0]
        ay = self._grid_overlap(y, self.cut_center[lanes, 1])[:, 0].flip(-1)
        bx = self._grid_overlap(x, self.fill_center[lanes, 0])[:, 0]
        by = self._grid_overlap(y, self.fill_center[lanes, 1])[:, 0].flip(-1)
        a_bins = (ax[:, :, None] * ay[:, None, :]).flatten(1)
        b_bins = (bx[:, :, None] * by[:, None, :]).flatten(1)
        in_a, in_b = a_bins.sum(1).clamp(0, 1), b_bins.sum(1).clamp(0, 1)
        before = self.height[location]
        after = before + net / CELL_AREA
        self.height[location] = after
        if getattr(self.world, "flat_cut_correction", False):
            # The reserve is tied to the still-intact surface. Any mechanism that
            # removes it debits the same reserve, including a later geometric cut.
            # A clod settling here buries that face; fracture must start afresh.
            if cut is not None:
                self._failed_floor[location] = (self._failed_floor[location] - cut).clamp_min(0.)
            else:
                self._failed_floor[location] = 0.
        self.net_cut_m3.index_add_(0, lanes, -net * in_a)
        self.net_fill_m3.index_add_(0, lanes, net * in_b)
        self.cut_grid_m3.index_add_(0, lanes, a_bins * ((after.clamp_min(0)-before.clamp_min(0))*CELL_AREA)[:, None])
        self.fill_grid_m3.index_add_(0, lanes, b_bins * (((-after).clamp_min(0)-(-before).clamp_min(0))*CELL_AREA)[:, None])
        if cut is not None:
            metrics = getattr(self.world, "preview_metrics", None)
            if metrics is not None:
                metrics.record_cut_a(lanes, cut * in_a)
            deposit = self._deposited[location]
            a_fraction = (self._deposited_a[location] / deposit.clamp_min(1e-12)).clamp(0, 1)
            recut = torch.minimum(cut, deposit)
            recut_a = recut * a_fraction
            self._deposited[location] = (deposit - recut).clamp_min(0)
            self._deposited_a[location] = (self._deposited_a[location] - recut_a).clamp_min(0)
            self.retained_a_in_b_m3.index_add_(0, lanes, -recut_a * in_b)
            return recut_a + (cut - recut) * in_a
        self._deposited[location] += net
        self._deposited_a[location] += incoming_a
        self.retained_a_in_b_m3.index_add_(0, lanes, incoming_a * in_b)

    def apply_surface_support(self, active, dt):
        data = self.bodies.data
        xyz = data.object_link_pos_w - self.origins[:, None, :]
        normal, gap, raised = surface_contact(self.height, xyz, self.radius)
        forces, torques = contact_wrench(normal, gap, raised & self.live & active[:, None],
                                         data.object_com_lin_vel_w, data.object_com_ang_vel_w, self.radius,
                                         self.world.grain_mass_by_lane, dt, self.world.settings["gravity_m_s2"])
        view = self.bodies.root_physx_view
        view.apply_forces_and_torques_at_position(
            force_data=self.bodies.reshape_data_to_view(forces).contiguous(),
            torque_data=self.bodies.reshape_data_to_view(torques).contiguous(),
            position_data=None,
            indices=torch.arange(view.count, device=xyz.device, dtype=torch.int32),
            is_global=True,
        )

    def _settle(self, xyz, inside, active, dt):
        slow = self.bodies.data.object_com_lin_vel_w.square().sum(-1) < .15**2
        at_floor = (xyz[:, :, 2] - self.radius).abs() <= .04
        if getattr(self.world, "flat_cut_correction", False):
            _, gap, raised = surface_contact(self.height, xyz, self.radius)
            at_floor = torch.where(raised, gap.abs() <= .015, at_floor)
        in_map = ((xyz[:, :, :2] >= self.low_xy) & (xyz[:, :, :2] < -self.low_xy)).all(-1)
        resting = self.live & active[:, None] & ~inside & slow & at_floor & in_map
        self._settled_s = torch.where(resting, self._settled_s + dt, 0.)
        landed = self._settled_s >= .5
        escaped = self.live & active[:, None] & (~in_map | (xyz[:, :, 2] < -.5))
        lanes, slots = (landed | escaped).nonzero(as_tuple=True)
        if not lanes.numel():
            return
        self.escaped_m3 += escaped.sum(1) * self.grain_volume
        keep = landed[lanes, slots]
        ground_lane, ground_slot = lanes[keep], slots[keep]
        if ground_lane.numel():
            # Multiple particles can settle in one cell within a single tick.
            size = self.grid_size
            cell = ((xyz[ground_lane, ground_slot, :2] - self.low_xy) / CELL_SIZE_M).floor().long().clamp(0, size-1)
            key = (ground_lane * size + cell[:, 0]) * size + cell[:, 1]
            unique, inverse, counts = torch.unique(key, return_inverse=True, return_counts=True)
            total = counts.to(self.height.dtype) * self.grain_volume
            a_volume = torch.zeros_like(total).index_add_(0, inverse, self._source_a[ground_lane, ground_slot])
            self._ledger(unique // (size**2), unique // size % size, unique % size,
                         total, incoming_a=a_volume)
        self._write_slots(lanes, slots)
        self.live[lanes, slots] = False
        self._settled_s[lanes, slots] = 0.
        self._source_a[lanes, slots] = 0.

    def _horizontal_wedge(self, depth, dx, dy, width):
        """Clip the forward failure ray against each real height cell in the blade footprint."""
        contact = self.world.fee_contact
        along = dx * contact.cut_direction_xy[:, :1] + dy * contact.cut_direction_xy[:, 1:]
        # The horizontal rake, material and hence beta are shared across the strips.
        beta = contact.failure_angle_deg.reshape(self.world.count, -1)[:, :1]
        tangent = torch.deg2rad(beta).tan()
        # Keep the swept bed behind the lip; cap the forward reach at one blade width.
        start = (along - CELL_SIZE_M / 2).clamp(-.12, width)
        end = (along + CELL_SIZE_M / 2).clamp(-.12, width)
        end = torch.minimum(end, depth / tangent.clamp_min(1e-8))
        covered = (end - start).clamp_min(0.)
        # Average the piecewise-linear cut thickness over the covered cell interval.
        positive_run = (end.clamp_min(0.).square() - start.clamp_min(0.).square()).clamp_min(0.)
        depth = (depth - tangent * positive_run / (2 * covered.clamp_min(1e-8))).clamp_min(0.)
        return depth, covered / CELL_SIZE_M

    def _release(self, previous, tip, quat, position, xyz, active):
        # Pending micro-cuts follow world cells as the 5x5 stencil moves with the lip.
        # Soil stays on the raster until one whole particle can be placed outside the mouth.
        corner = (((tip[:, :2] - self.low_xy) / CELL_SIZE_M).floor().long()-2).clamp(0, self.grid_size-5)
        ix, iy = corner[:, :1] + self._patch_x, corner[:, 1:] + self._patch_y
        ox, oy = ix - self._corner[:, :1], iy - self._corner[:, 1:]
        overlap = (ox >= 0) & (ox < 5) & (oy >= 0) & (oy < 5)
        pending = self._pending.gather(1, (5 * ox + oy).clamp(0, 24)) * overlap
        self._corner = corner
        top = self.height[self._lanes, ix, iy]
        w, qx, qy, qz = quat.unbind(1)
        sx, sy = 2*(qx*qy-w*qz), 1-2*(qx.square()+qz.square())
        length = (sx.square()+sy.square()).sqrt().clamp_min(1e-6)
        sx, sy = sx[:, None]/length[:, None], sy[:, None]/length[:, None]
        dx, dy = self.positions[ix] - tip[:, :1], self.positions[iy] - tip[:, 1:2]
        contact = self.world.fee_contact
        width = contact.settings["blade_width_m"]
        horizontal_reference = contact.settings.get("failure_angle_reference") == "horizontal"
        lateral = dx*sx + dy*sy
        area = ((width/2 + CELL_SIZE_M/2 - lateral.abs()) / CELL_SIZE_M).clamp(0, 1)
        travel = tip - previous
        advance = (travel[:, :1]*sy - travel[:, 1:2]*sx).abs()
        advance += .15 * (travel[:, :1]*sx + travel[:, 1:2]*sy).abs() + (-travel[:, 2:3]).clamp_min(0)
        depth = (top - tip[:, 2:3]).clamp_min(0)
        in_map = ((tip[:, :2] >= self.low_xy) & (tip[:, :2] < -self.low_xy)).all(-1)
        floor_path = getattr(self.world, "flat_cut_correction", False)
        if floor_path:
            on_floor = contact.floor_indent > 0
            # Debit soil above the blade at this part of its width, including
            # when the outer tooth is downhill of a centre tooth in free air.
            local_y = (lateral / length[:, None]).clamp(TOOTH_LATERAL_M[0], TOOTH_LATERAL_M[-1])
            side_z = 2*(w*qx + qy*qz)
            depth = (top - tip[:, 2:3] - local_y * side_z[:, None]).clamp_min(0)
            # Count only the accessible slice, even after the virtual heightfield
            # has sunk below the rigid roadbed. Never debit a deep pit.
            depth = torch.where(on_floor[:, None], (top + contact.floor_indent[:, None]).clamp_min(0), depth)
            floor_pending = self._failed_floor[self._lanes, ix, iy]
            pending = torch.where(on_floor[:, None], floor_pending, pending)
        if horizontal_reference:
            depth, coverage = self._horizontal_wedge(depth, dx, dy, width)
        else:
            coverage = ((.12 + CELL_SIZE_M/2 - (dx*sy - dy*sx).abs()) / CELL_SIZE_M).clamp(0, 1)
        area *= coverage * CELL_AREA
        enabled = active & in_map & ((depth * area).sum(1) > 0) & ~self.live.all(1)
        pending *= enabled[:, None]
        capacity = (depth * area - pending).clamp_min(0)
        proposal = torch.minimum(capacity, advance * area) * (enabled & self.world.yielded)[:, None]
        if floor_path:
            cell = ((tip[:, :2] - self.low_xy) / CELL_SIZE_M).floor().long().clamp(0, self.grid_size-1)
            face = (self._lanes[:, 0], cell[:, 0], cell[:, 1])
            used = self._unseen_used[face]
            extra = torch.minimum(contact.unresolved_sweep, (contact.floor_indent - used).clamp_min(0.))
            floor_yield = on_floor & enabled & self.world.yielded
            self._unseen_used[face] = used + torch.where(floor_yield, extra, 0.)
            # width × actual soil cover × sagittal travel; distribute the credit
            # over the width of the blade. A pure downward load earns no sweep.
            share = area / area.sum(1, keepdim=True).clamp_min(1e-12)
            swept = width * depth * (contact.actual_sweep.abs() + extra)[:, None] * share
            proposal = torch.where(on_floor[:, None],
                                   torch.minimum(capacity, swept) * floor_yield[:, None], proposal)
        total = proposal.sum(1)
        scale = ((self.grain_volume - pending.sum(1)).clamp_min(0) / total.clamp_min(1e-12)).clamp_max(1.)
        pending += proposal * scale[:, None]
        self._pending = pending
        if floor_path:
            # A brief loss of contact does not heal a partially failed floor cell.
            self._failed_floor[self._lanes, ix, iy] = torch.where(
                (on_floor & enabled)[:, None], pending, floor_pending)
            self._pending = torch.where(on_floor[:, None], 0., pending)
        ready = enabled & self.world.yielded & (pending.sum(1) >= self.grain_volume*(1-1e-6))
        if floor_path:
            ready &= on_floor | (total > 0)
        else:
            ready &= total > 0
        lanes = ready.nonzero().flatten()
        if not lanes.numel():
            return
        sites = from_bucket_local(self._sites[lanes], position[lanes], quat[lanes])
        if floor_path:
            # Existing mouth sites can sit below solid ground. Offer nearby points
            # on the open side or beyond the teeth at a sphere radius above grade.
            # Check against the shell and teeth before releasing a physical body.
            ground_sites = sites.clone()
            ground_sites[:, :, 2] = self.radius + .012
            perp = torch.cat((sy[lanes], -sx[lanes]), 1)[:, None, :]
            centers = tip[lanes, None, :2] + (sites[:, :, :2] - sites[:, :1, :2])
            offset = (self.radius + .08) * perp
            extra_sites = torch.cat((ground_sites, ground_sites, ground_sites), 1)
            extra_sites[:, 3:6, :2] = centers + offset
            extra_sites[:, 6:9, :2] = centers - offset
            local = to_bucket_local(extra_sites, position[lanes], quat[lanes])
            lx, lz = local[:, :, 0], local[:, :, 2]
            rim_x, rim_z = REAR[0][0], -REAR[0][1]
            slope = -rim_z / (1.2300036 - rim_x)
            outside = ((rim_z + slope*(lx-rim_x)-lz) / math.sqrt(1+slope**2) > self.radius+.06)
            outside |= lx > 1.26+self.radius
            loading_sites = from_bucket_local(self._loading_sites[lanes], position[lanes], quat[lanes])
            mouth_count = sites.shape[1]
            first_loading = mouth_count + extra_sites.shape[1]
            sites = torch.cat((sites, extra_sites, loading_sites), 1)
        distances = torch.cdist(sites, xyz[lanes]).masked_fill(~self.live[lanes, None, :], math.inf).amin(2)
        # Restrict release sites to the soil skin and keep new grains clear of the rigid floor.
        ij = ((sites[:, :, :2] - self.low_xy) / CELL_SIZE_M - .5).clamp(0, self.grid_size-1)
        lo, hi = ij.long(), (ij.long()+1).clamp_max(self.grid_size-1)
        fx, fy = (ij-lo).unbind(-1)
        row = lanes[:, None]
        near = torch.lerp(self.height[row, lo[...,0],lo[...,1]], self.height[row, hi[...,0],lo[...,1]], fx)
        far = torch.lerp(self.height[row, lo[...,0],hi[...,1]], self.height[row, hi[...,0],hi[...,1]], fx)
        available = (distances >= 2 * self.radius + .004) & (sites[:, :, 2] > self.radius+.01)
        skin = torch.lerp(near, far, fy)
        if floor_path:
            skin = torch.where(on_floor[lanes, None], skin.clamp_min(0.), skin)
            available[:, mouth_count:first_loading] &= on_floor[lanes, None] & outside
        clearance = sites[:, :, 2] - self.radius - skin
        if floor_path:
            # A tooth can displace a failed clod onto its working face. Limit
            # the gap beneath that clod to one diameter during an active cut.
            available[:, :first_loading] &= clearance[:, :first_loading] <= .02
            advancing = (contact.actual_sweep[lanes].abs() + contact.unresolved_sweep[lanes]) > 1e-6
            available[:, first_loading:] &= (clearance[:, first_loading:] <= 2 * self.radius) & advancing[:, None]
        else:
            available &= clearance <= .02
        # Try the regular mouth sites first, rotating each triplet independently.
        site_ids = torch.arange(first_loading if floor_path else self._sites.shape[1], device=tip.device)
        candidates = 3*(site_ids//3) + (self._site_seq[lanes, None] + site_ids) % 3
        if floor_path:
            # Feed the tooth in the strip where the terrain was actually debited.
            cut_share = pending[lanes] / pending[lanes].sum(1, keepdim=True).clamp_min(1e-12)
            lateral_at_cut = (cut_share * local_y[lanes]).sum(1)
            lateral_at_site = self._loading_sites[lanes, :, 1]
            by_source = (lateral_at_site - lateral_at_cut[:, None]).abs().argsort(1) + first_loading
            candidates = torch.cat((candidates[:, :mouth_count], by_source, candidates[:, mouth_count:]), 1)
        order = available.gather(1, candidates).int().argmax(1, keepdim=True)
        preferred = candidates.gather(1, order)[:, 0]
        valid = available.any(1)
        release_pos = sites[torch.arange(len(lanes), device=tip.device), preferred][valid]
        lanes = lanes[valid]
        if not lanes.numel():
            return
        slots = (~self.live[lanes]).int().argmax(1)
        self._write_slots(lanes, slots, release_pos)
        # Returning to adjacent partly failed patches can collect more than one
        # clod's worth of credit. Commit precisely the volume placed in this slot.
        local_credit = pending[lanes]
        cut = local_credit
        if floor_path:
            factor = torch.where(on_floor[lanes, None], self.grain_volume / local_credit.sum(1, keepdim=True), 1.)
            cut = local_credit * factor
        cell_lanes = lanes[:, None].expand(-1, 25).flatten()
        a = self._ledger(cell_lanes, ix[lanes].flatten(), iy[lanes].flatten(), -cut.flatten(), cut=cut.flatten())
        self._source_a[lanes, slots] = a.reshape(-1, 25).sum(1).clamp(0, self.grain_volume)
        self.live[lanes, slots] = True
        self._pending[lanes] = 0.
        self._site_seq[lanes] = (preferred[valid] + 1) % 3
        self.spawned_count[lanes] += 1

    def step(self, previous_tip, tip, bucket_angle, active, dt, *, bucket_quat):
        position = self.world.snap["bucket_position"]
        finite = (torch.isfinite(previous_tip).all(1) & torch.isfinite(tip).all(1)
                  & torch.isfinite(bucket_quat).all(1) & torch.isfinite(position).all(1))
        active = active & finite
        xyz = self.bodies.data.object_link_pos_w - self.origins[:, None, :]
        inside = inside_bucket(to_bucket_local(xyz, position, bucket_quat)) & self.live
        self.payload_m3[:] = inside.sum(1) * self.grain_volume
        self.payload_a_m3[:] = (inside * self._source_a).sum(1)
        self._settle(xyz, inside, active, dt)
        self._release(previous_tip.nan_to_num(), tip.nan_to_num(), bucket_quat.nan_to_num(),
                      position.nan_to_num(), xyz, active)
