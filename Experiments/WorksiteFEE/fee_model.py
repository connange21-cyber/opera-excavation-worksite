"""Reece/McKyes 2D soil wedge with uniform surcharge and zero blade adhesion.

The force is the resultant at incipient failure of a wide blade. Runtime
uses the acute rake between the moving tooth face and the horizontal in the
vertical plane of travel. Archived settings can use the local soil tangent.
Depth is vertical soil cover above the tip.
Cohesion and surcharge are in Pa, mass density in kg/m3, and force in N.
See S. Singh, 1995, section 5.1.2.1, equations 8–11, figures 55–56:
https://publications.ri.cmu.edu/storage/publications/pub_files/pub1/singh_sanjiv_1995_3/singh_sanjiv_1995_3.pdf
"""

from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path


DEFAULT_SETTINGS = Path(__file__).resolve().parents[2] / "Assets/Resources/WorksiteFEE/settings.json"
TRAINING_SOIL_PRESET = Path(__file__).resolve().parents[2] / "Training/WorksiteFEE/soil-training.json"
_U32_MASK = 0xffffffff
_GOLDEN = 0x9e3779b9


def load_settings(path=None, *, training_preset=None, refresh_motion=False, preview_soil=None):
    """Resolve a full snapshot or soil override against the common machine settings."""
    settings = json.loads(DEFAULT_SETTINGS.read_text(encoding="utf-8-sig"))
    motion = {key: settings[key] for key in ("swing_rate_deg_s", "turn_rate_deg_s", "match_track_turn_rate")}
    if path is not None:
        override = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        # Full old run snapshots contain their calibrated blade properties. Partial
        # soil-only overrides still inherit the current machine and failure model.
        if "interface_friction_deg" in override:
            settings.pop("interface_friction_rad_range", None)
        if "blade_width_m" in override and "interface_friction_deg" in override:
            settings.pop("failure_angle_model", None)
            settings.pop("failure_angle_reference", None)
            settings.pop("zone_area_scale", None)
            settings.pop("zone_min_gap_m", None)
            settings.pop("mound_radius_scale", None)
            settings.pop("pit_depth_scale", None)
            settings.pop("swing_rate_deg_s", None)
            settings.pop("match_track_turn_rate", None)
        if "density_kg_m3" in override and "unit_weight_kn_m3_range" not in override:
            settings.pop("unit_weight_kn_m3_range", None)
        settings.update(override)
    if refresh_motion:
        settings.update(motion)
    if training_preset is not None:
        # Apply the current training overrides after loading the source snapshot.
        preset = json.loads(Path(training_preset).read_text(encoding="utf-8-sig"))
        if "density_kg_m3" in preset and "unit_weight_kn_m3_range" not in preset:
            settings.pop("unit_weight_kn_m3_range", None)
        settings.update(preset)
    if preview_soil is not None:
        gamma, cohesion, phi = preview_soil
        if (not all(math.isfinite(v) for v in (gamma, cohesion, phi))
                or gamma <= 0 or cohesion < 0 or not 0 <= phi < 90):
            raise ValueError("Preview soil needs positive γ (kN/m³), nonnegative c (kPa) and 0 ≤ φ < 90°.")
        gravity = settings["gravity_m_s2"]
        if not math.isfinite(gravity) or gravity <= 0:
            raise ValueError("gravity_m_s2: expected a finite positive value")
        settings.pop("unit_weight_kn_m3_range", None)
        settings["density_kg_m3"] = gamma * 1000. / gravity
        settings["profiles"] = [dict(name="manual", cohesion_pa=[cohesion*1000.] * 2, friction_deg=[phi] * 2)]
    positive = ("blade_width_m", "density_kg_m3", "gravity_m_s2", "tangential_stiffness_n_m",
                "normal_stiffness_n_m", "max_indent_force_n")
    for key in (*positive, "surcharge_pa", "normal_damping_ns_m"):
        v = settings[key]
        if not math.isfinite(v) or v < 0 or (key in positive and v == 0):
            raise ValueError(f"{key}: expected a finite {'positive' if key in positive else 'nonnegative'} value")
    if not 0 < settings["rake_deg"] <= 90 or not 0 <= settings["interface_friction_deg"] < 90:
        raise ValueError("Expected 0 < rake_deg <= 90 and 0 <= interface_friction_deg < 90.")
    if "interface_friction_rad_range" in settings:
        bounds = settings["interface_friction_rad_range"]
        if (not isinstance(bounds, list) or len(bounds) != 2
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in bounds)
                or not 0 <= bounds[0] <= bounds[1] < math.pi / 2):
            raise ValueError("interface_friction_rad_range must contain two ordered radians in [0, π/2).")
    if "unit_weight_kn_m3_range" in settings:
        bounds = settings["unit_weight_kn_m3_range"]
        if (not isinstance(bounds, list) or len(bounds) != 2
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in bounds)
                or not 0 < bounds[0] <= bounds[1]):
            raise ValueError("unit_weight_kn_m3_range must contain two ordered positive unit weights in kN/m³.")
    if settings.get("failure_angle_model", "minimum_ng") not in ("minimum_ng", "vt_6_11"):
        raise ValueError("Unknown FEE failure_angle_model.")
    if settings.get("failure_angle_reference", "surface") not in ("surface", "horizontal"):
        raise ValueError("Unknown FEE failure_angle_reference.")
    for key in ("zone_area_scale", "mound_radius_scale", "pit_depth_scale"):
        scale = settings.get(key, 1.)
        if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"{key}: expected a positive finite scale.")
    gap = settings.get("zone_min_gap_m", 0.)
    if type(gap) not in (int, float) or not math.isfinite(gap) or gap < 0:
        raise ValueError("zone_min_gap_m: expected a nonnegative finite gap in metres.")
    swing = settings.get("swing_rate_deg_s", 7.)
    if type(swing) not in (int, float) or not math.isfinite(swing) or swing <= 0:
        raise ValueError("swing_rate_deg_s: expected a positive finite rate.")
    if type(settings.get("match_track_turn_rate", False)) is not bool:
        raise ValueError("match_track_turn_rate: expected true or false.")
    if "mound_height_m" in settings:
        height = settings["mound_height_m"]
        if (not isinstance(height, list) or len(height) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in height)
                or not 0 <= height[0] <= height[1]):
            raise ValueError("mound_height_m must be [minimum, maximum] in finite nonnegative metres.")
    profiles = settings["profiles"]
    names = [p["name"] for p in profiles]
    if not names or not all(names) or len(set(names)) != len(names):
        raise ValueError("Provide at least one soil profile; profile names must be nonempty and unique.")
    for p in profiles:
        c0, c1 = p["cohesion_pa"]
        f0, f1 = p["friction_deg"]
        if not (0 <= c0 <= c1 < math.inf and 0 <= f0 <= f1 < 90):
            raise ValueError(f"Invalid cohesion/phi range in profile {p['name']}.")
    return settings


@dataclass(frozen=True)
class SoilMaterial:
    profile: str
    cohesion_pa: float
    friction_deg: float
    density_kg_m3: float
    interface_friction_rad: float | None = None


def _draw(seed, episode, channel):
    """Unsigned 32-bit Murmur3 avalanche; mirrored by the Unity sampler."""
    x = (int(seed) + int(episode) * 0xd1b54a35 + channel * _GOLDEN) & _U32_MASK
    x = ((x ^ (x >> 16)) * 0x85ebca6b) & _U32_MASK
    x = ((x ^ (x >> 13)) * 0xc2b2ae35) & _U32_MASK
    return x ^ (x >> 16)


def sample_soil(settings, seed, episode=0, profile=None):
    """Draw one material per episode; specifying a profile allows matched soil-strength trials."""
    profiles = settings["profiles"]
    if profile is None:
        selected = profiles[_draw(seed, episode, 1) % len(profiles)]
    else:
        selected = next((p for p in profiles if p["name"] == profile), None)
        if selected is None:
            raise ValueError(f"Unknown soil profile {profile!r}; choose from {[p['name'] for p in profiles]}.")
    values = []
    for channel, key in ((2, "cohesion_pa"), (3, "friction_deg")):
        low, high = selected[key]
        fraction = (_draw(seed, episode, channel) >> 8) / (1 << 24)
        values.append(low + fraction * (high - low))
    delta = math.radians(settings["interface_friction_deg"])
    if "interface_friction_rad_range" in settings:
        low, high = settings["interface_friction_rad_range"]
        fraction = (_draw(seed, episode, 5) >> 8) / (1 << 24)
        delta = low + fraction * (high - low)
    density = settings["density_kg_m3"]
    if "unit_weight_kn_m3_range" in settings:
        low, high = settings["unit_weight_kn_m3_range"]
        fraction = (_draw(seed, episode, 6) >> 8) / (1 << 24)
        density = (low + fraction * (high - low)) * 1000. / settings["gravity_m_s2"]
    return SoilMaterial(selected["name"], *values, density, delta)


def sample_mound_height(settings, seed, episode):
    """Nominal crest height in metres. Channel 4 is independent of material and layout."""
    low, high = settings["mound_height_m"]
    fraction = (_draw(seed, episode, 4) >> 8) / (1 << 24)
    return low + fraction * (high - low)


@lru_cache(maxsize=4096)
def _wedge_factors(rake_deg, interface_deg, friction_deg, model):
    if not (0 < rake_deg <= 90 and 0 <= interface_deg < 90 and 0 <= friction_deg < 90):
        raise ValueError("Invalid rake or friction angle for the flat-blade wedge.")
    rake, delta, phi = map(math.radians, (rake_deg, interface_deg, friction_deg))
    cot_rake = 1 / math.tan(rake)
    cs, sn = math.cos(rake + delta), math.sin(rake + delta)
    if model == "vt_6_11":
        beta = math.pi / 2 - (rake + delta + phi) / 2
        if not 0 < beta < math.acos(1e-6):
            raise ValueError("No forward FEE failure plane for these angles.")
        cot_beta, cot_slip = 1 / math.tan(beta), 1 / math.tan(beta + phi)
        denominator = cs + sn * cot_slip
        if denominator <= 1e-8:
            raise ValueError("No admissible FEE resistance for these angles.")
        ng = (cot_rake + cot_beta) / (2 * denominator)
        nc = (1 + cot_beta * cot_slip) / denominator
        return ng, nc, 2 * ng
    # Archived simulations: for a smooth, upright blade in frictionless
    # soil N_gamma is constant, and Nc reaches its minimum at beta = 45°.
    if (rake_deg, interface_deg, friction_deg) == (90., 0., 0.):
        return .5, 2., 1.
    best_gamma = math.inf
    for beta_deg in range(1, 90):
        beta = math.radians(beta_deg)
        cot_beta = 1 / math.tan(beta)
        cot_slip = 1 / math.tan(beta + phi)
        denominator = cs + sn * cot_slip
        if denominator <= 1e-8:
            continue
        n_gamma = (cot_rake + cot_beta) / (2 * denominator)
        if n_gamma < best_gamma:
            best_gamma = n_gamma
            n_c = (1 + cot_beta * cot_slip) / denominator
    if not math.isfinite(best_gamma):
        raise ValueError("No admissible FEE slip plane for these angles.")
    return best_gamma, n_c, 2 * best_gamma


def cutting_force_n(settings, soil, depth_m, rake_deg=None):
    """Return the positive resultant resistance at failure, including overburden and cohesion."""
    if not math.isfinite(depth_m):
        raise ValueError("depth_m must be finite.")
    if depth_m <= 0:
        return 0.
    rake = settings["rake_deg"] if rake_deg is None else rake_deg
    delta_deg = (settings["interface_friction_deg"] if soil.interface_friction_rad is None
                 else math.degrees(soil.interface_friction_rad))
    ng, nc, nq = _wedge_factors(rake, delta_deg, soil.friction_deg, settings.get("failure_angle_model", "minimum_ng"))
    return settings["blade_width_m"] * depth_m * (
        soil.density_kg_m3 * settings["gravity_m_s2"] * depth_m * ng
        + soil.cohesion_pa * nc + settings["surcharge_pa"] * nq)


def reaction_components(settings, rake_deg=None, *, interface_friction_rad=None):
    """Reference unit loading on a level surface with a face rising behind the tip."""
    rake = settings["rake_deg"] if rake_deg is None else rake_deg
    delta = math.radians(settings["interface_friction_deg"]) if interface_friction_rad is None else interface_friction_rad
    theta = math.radians(rake) + delta
    return math.sin(theta), -math.cos(theta)


def contact_angles(face_w, direction_xy, surface_gradient, *, include_reaction=False, interface_friction_deg=0.,
                   interface_friction_rad=None, horizontal_reference=False):
    """Effective rake, signed grade and section validity; optionally return (opposing, up) unit load."""
    import torch

    if surface_gradient.ndim == face_w.ndim + 1:
        face_w = face_w.unsqueeze(-2)
        direction_xy = direction_xy.unsqueeze(-2)
    along = (face_w[..., :2] * direction_xy).sum(-1)
    up = face_w[..., 2]
    grade = (surface_gradient * direction_xy).sum(-1)
    # Dot and cross with the reference tangent in section coordinates.
    if horizontal_reference:
        rake = torch.rad2deg(torch.atan2(up.abs(), along.abs())).expand_as(grade)
    else:
        rake = torch.rad2deg(torch.atan2((up - along * grade).abs(), (along + up * grade).abs()))
    slope = torch.rad2deg(torch.atan(grade))
    length_sq = along.square() + up.square()
    valid = ((direction_xy.square().sum(-1) > .5) & (length_sq > 1e-10) & torch.isfinite(grade)
             & torch.isfinite(rake) & torch.isfinite(slope))
    angles = (torch.where(valid, rake.clamp(1., 90.), 0.), torch.where(valid, slope, 0.), valid)
    if not include_reaction:
        return angles
    # The USD collision face points from toe to heel. In travel/up coordinates
    # use the normal opposing travel, and friction pointing along the face to the heel.
    # This direction depends on the actual steel face even for cuts into steep banks.
    length = length_sq.clamp_min(1e-10).sqrt()
    a, b = along / length, up / length
    if interface_friction_rad is None:
        delta = math.radians(interface_friction_deg)
        cs, sn = math.cos(delta), math.sin(delta)
    else:
        delta = torch.as_tensor(interface_friction_rad, device=b.device, dtype=b.dtype)
        if delta.ndim == 1 and b.ndim == 2:
            delta = delta[:, None]
        cs, sn = torch.cos(delta), torch.sin(delta)
    opposing = b.abs() * cs - a * sn
    upward = torch.where(b >= 0, a, -a) * cs + b * sn
    return (*angles, torch.where(valid, opposing, 0.), torch.where(valid, upward, 0.))


@lru_cache(maxsize=16)
def _candidate_degrees(device):
    import torch

    return torch.arange(1, 90, dtype=torch.float64, device=device)


def wedge_directions(friction_deg):
    """Cots for the 89 admissible candidates on each soil lane, reusable across contacts."""
    import torch

    phi = torch.deg2rad(friction_deg.double()).unsqueeze(-1)
    beta = torch.deg2rad(_candidate_degrees(phi.device))
    return 1 / torch.tan(beta), 1 / torch.tan(beta + phi)


def solve_wedge_batch(settings, rake_deg, friction_deg, *, surface_slope_deg=None, directions=None,
                      interface_friction_rad=None):
    """Solve per-lane/strip Nγ, Nc, Nq and β above the configured reference."""
    import torch

    delta = torch.as_tensor(math.radians(settings["interface_friction_deg"]) if interface_friction_rad is None
                            else interface_friction_rad, dtype=torch.float64, device=rake_deg.device)
    if delta.ndim == 1 and rake_deg.ndim == 2:
        delta = delta[:, None]
    if settings.get("failure_angle_reference") == "horizontal":
        surface_slope_deg = None
    slope = torch.as_tensor(0. if surface_slope_deg is None else surface_slope_deg,
                            dtype=torch.float64, device=rake_deg.device)
    if slope.ndim == 1 and rake_deg.ndim == 2:
        slope = slope[:, None]
    if settings.get("failure_angle_model") == "vt_6_11":
        # Virginia Tech, Calculation Methodology, Eq. (6-11): the source
        # labels the blade angle β and the rupture angle ρ; our β is the latter.
        phi = torch.deg2rad(friction_deg.double())
        if phi.ndim == 1 and rake_deg.ndim == 2:
            phi = phi[:, None]
        rake = torch.deg2rad(rake_deg.double())
        beta = math.pi / 2 - (rake + delta + phi) / 2
        cot_beta, cot_slip = 1 / torch.tan(beta), 1 / torch.tan(beta + phi)
        theta = rake + delta
        denominator = torch.cos(theta) + torch.sin(theta) * cot_slip
        ng = (1 / torch.tan(rake) + cot_beta) / (2 * denominator)
        nc = (1 + cot_beta * cot_slip) / denominator
        beta_deg = torch.rad2deg(beta)
        valid = ((rake_deg > 0) & (rake_deg <= 90) & (beta > 0) & (beta < math.pi / 2)
                 & (slope.abs() <= 90) & (beta_deg + slope < math.degrees(math.acos(1e-6)))
                 & (denominator > 1e-8) & torch.isfinite(ng) & torch.isfinite(nc))
        ng, nc, beta_deg = (torch.where(valid, value, 0.).to(rake_deg.dtype) for value in (ng, nc, beta_deg))
        return ng, nc, 2 * ng, beta_deg, valid

    cot_beta, cot_slip = directions if directions is not None else wedge_directions(friction_deg)
    if rake_deg.ndim == friction_deg.ndim + 1:
        cot_slip = cot_slip.unsqueeze(-2)
        friction_deg = friction_deg.unsqueeze(-1)
    rake = torch.deg2rad(rake_deg.double()).unsqueeze(-1)
    theta = rake + delta.unsqueeze(-1)
    denominator = torch.cos(theta) + torch.sin(theta) * cot_slip
    ng = ((1 / torch.tan(rake)) + cot_beta) / (2 * denominator)
    rejected = (denominator <= 1e-8) | ~torch.isfinite(ng)
    rankine_index = 44
    if surface_slope_deg is not None:
        # β is measured above a sloping tangent. An overhanging plane cannot
        # open a forward failure wedge in this heightfield (cos(β + slope) > 1e−6).
        limit = math.degrees(math.acos(1e-6)) - slope.unsqueeze(-1)
        rejected = rejected | (slope.abs() > 90.).unsqueeze(-1) | ~(_candidate_degrees(rake.device) < limit)
        rankine_index = (torch.ceil(limit) - 2).nan_to_num(0.).clamp(0, 44).long()
    ng = ng.masked_fill(rejected, math.inf)
    index = ng.argmin(dim=-1, keepdim=True)
    # At this analytical limit the Nγ minima tie. The admissible angle
    # nearest 45° minimizes Nc and gives Nc=2 if the slope permits it.
    index = torch.where(((friction_deg == 0) & (rake_deg == 90) & (delta == 0))[..., None], rankine_index, index)
    best = ng.gather(-1, index).squeeze(-1)
    valid = torch.isfinite(best) & (rake_deg > 0) & (rake_deg <= 90)
    chosen_slip = cot_slip.expand_as(denominator).gather(-1, index)
    nc = ((1 + cot_beta[index] * chosen_slip) / denominator.gather(-1, index)).squeeze(-1)
    ng = torch.where(valid, best, 0.).to(rake_deg.dtype)
    nc = torch.where(valid, nc, 0.).to(rake_deg.dtype)
    beta = torch.where(valid, index.squeeze(-1) + 1, 0).to(rake_deg.dtype)
    return ng, nc, 2 * ng, beta, valid


def wedge_factors_batch(settings, friction_deg, *, interface_friction_rad=None):
    """Fixed-angle analytical reference for callers without robot kinematics."""
    rake = friction_deg.new_full(friction_deg.shape, settings["rake_deg"])
    return solve_wedge_batch(settings, rake, friction_deg, interface_friction_rad=interface_friction_rad)[:3]


def cutting_force_batch_n(settings, depth_m, cohesion_pa, friction_deg, density_kg_m3, *, factors=None, per_strip=False,
                          interface_friction_rad=None):
    """Total resistance, or each equal-width strip's contribution for directional projection."""
    ng, nc, nq = factors if factors is not None else wedge_factors_batch(
        settings, friction_deg, interface_friction_rad=interface_friction_rad)
    d = depth_m.clamp_min(0)
    width = settings["blade_width_m"]
    if d.ndim == 2:
        width /= d.shape[1]
        if getattr(cohesion_pa, "ndim", 0) == 1:
            cohesion_pa = cohesion_pa[:, None]
        if getattr(density_kg_m3, "ndim", 0) == 1:
            density_kg_m3 = density_kg_m3[:, None]
        if ng.ndim == 1:
            ng, nc, nq = ng[:, None], nc[:, None], nq[:, None]
    force = width * d * (
        density_kg_m3 * settings["gravity_m_s2"] * d * ng + cohesion_pa * nc + settings["surcharge_pa"] * nq)
    return force.sum(dim=1) if d.ndim == 2 and not per_strip else force
