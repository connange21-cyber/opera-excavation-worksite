"""Soil-contact blade loads and regional earthwork measured during FEE playback."""
import torch


def blade_touches(view, dt):
    """Per-lane PhysX contact: touching/penetrating, or carrying a normal impulse."""
    normal_load, _, _, separation, counts, starts = view.get_contact_data(dt)
    touching = (separation.flatten() <= 0.) | (normal_load.flatten().abs() > 0.)
    # Each (lane, collider) owns a slice of the shared point buffer. Ignore unused
    # slots and positive-gap speculative contacts with zero load.
    prefix = torch.nn.functional.pad(touching.cumsum(0, dtype=torch.long), (1, 0))
    counts = counts.long()
    starts = torch.where(counts > 0, starts.long(), 0)
    return (prefix[starts + counts] > prefix[starts]).any(dim=1)


class PreviewMetrics:
    def __init__(self, count, device):
        # Per episode: ∫|F| dt (N·s) on soil, contact time (s), and gross excavation in A (m³).
        self.lanes = torch.zeros((count, 3), dtype=torch.float64, device=device)
        self.completed = 0
        self.impulse_ns = self.contact_seconds = self.cut_a_m3 = self.fill_b_m3 = self.reward_sum = 0.

    def reset_lanes(self, indices):
        self.lanes[indices] = 0.

    def sample_blade(self, active, reading, soil_contact, floor_is_soil, dt):
        ground = reading["blade_ground_force_w"]
        # The native roadbed stays at z=0 below virtual pits. Subtract its load there
        # even if the blade is simultaneously touching a clod or a mound shoulder.
        soil_force = reading["blade_measured_force_w"] - torch.where(floor_is_soil[:, None], 0., ground)
        measured_n = torch.linalg.vector_norm(soil_force, dim=1)
        sampled = active & soil_contact & torch.isfinite(measured_n)
        self.lanes[:, 0] += torch.where(sampled, measured_n, 0.).double() * dt
        self.lanes[:, 1] += sampled.to(torch.float64) * dt

    def record_cut_a(self, lanes, removed_in_a_m3):
        self.lanes[:, 2].index_add_(0, lanes, removed_in_a_m3.to(self.lanes.dtype))

    def finish(self, ids, task):
        # Snapshot before any of these lanes receives its next episode.
        values = torch.cat((self.lanes[ids], task.reward_sum[ids, None]), dim=1).sum(dim=0).tolist()
        impulse, duration, excavated, reward = values
        self.impulse_ns += impulse
        self.contact_seconds += duration
        self.cut_a_m3 += excavated
        if hasattr(task, "soil"):
            self.fill_b_m3 += task.soil.net_fill_m3[ids].sum(dtype=torch.float64).item()
        self.reward_sum += reward
        self.completed += ids.numel()

    def summary(self):
        return dict(mean_blade_reaction_n=self.impulse_ns / self.contact_seconds if self.contact_seconds else None,
                    mean_episode_reward=self.reward_sum / self.completed if self.completed else None,
                    mean_cut_a_l=1000. * self.cut_a_m3 / self.completed if self.completed else None,
                    mean_fill_b_l=1000. * self.fill_b_m3 / self.completed if self.completed else None,
                    blade_contact_seconds=self.contact_seconds)

    def update_panel(self, panel, target, task, done):
        # The viewer follows lane 0. A parked or settling lane has no current episode.
        displayed = bool((task.active[0] | done[0]).item())
        blade_n = reward = cut_l = fill_l = None
        if displayed:
            impulse, duration, excavated, reward = torch.cat((self.lanes[0], task.reward_sum[:1])).tolist()
            blade_n = impulse / duration if duration else None
            cut_l = 1000. * excavated
            fill_l = 1000. * task.soil.net_fill_m3[0].item() if hasattr(task, "soil") else 0.
        means = self.summary()
        panel.update_preview(completed=self.completed, target=target, mean_blade_n=means["mean_blade_reaction_n"],
                             mean_reward=means["mean_episode_reward"], mean_cut_a_l=means["mean_cut_a_l"],
                             mean_fill_b_l=means["mean_fill_b_l"], current_blade_n=blade_n, current_reward=reward,
                             current_cut_a_l=cut_l, current_fill_b_l=fill_l)
