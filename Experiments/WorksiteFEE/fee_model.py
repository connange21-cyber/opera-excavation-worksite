"""Reece/McKyes 2D soil wedge with uniform surcharge and zero blade adhesion.

The force is the resultant at incipient failure of a wide blade cutting
horizontally. Rake is the angle of the blade face above the ground, measured
from the surface behind the tip. Depth is vertical soil cover above the tip.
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


def load_settings(path=None, *, training_preset=None):
    """Resolve a full snapshot or soil override against the common machine settings."""
    settings = json.loads(DEFAULT_SETTINGS.read_text(encoding="utf-8-sig"))
    if path is not None:
        settings.update(json.loads(Path(path).read_text(encoding="utf-8-sig")))
    if training_preset is not None:
        # Warm starts keep the saved drive and FEE constants, but take the current
        # training soil. A preview instead uses its archived settings as written.
        settings.update(json.loads(Path(training_preset).read_text(encoding="utf-8-sig")))
    positive = ("blade_width_m", "density_kg_m3", "gravity_m_s2", "tangential_stiffness_n_m",
                "normal_stiffness_n_m", "max_indent_force_n")
    for key in (*positive, "surcharge_pa", "normal_damping_ns_m"):
        v = settings[key]
        if not math.isfinite(v) or v < 0 or (key in positive and v == 0):
            raise ValueError(f"{key}: expected a finite {'positive' if key in positive else 'nonnegative'} value")
    if not 0 < settings["rake_deg"] <= 90 or not 0 <= settings["interface_friction_deg"] < 90:
        raise ValueError("Expected 0 < rake_deg <= 90 and 0 <= interface_friction_deg < 90.")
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
        # Reject parameter combinations with no positive admissible wedge at input time.
        for f in (f0, f1):
            _wedge_factors(settings["rake_deg"], settings["interface_friction_deg"], f)
    return settings


@dataclass(frozen=True)
class SoilMaterial:
    profile: str
    cohesion_pa: float
    friction_deg: float
    density_kg_m3: float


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
    return SoilMaterial(selected["name"], *values, settings["density_kg_m3"])


def sample_mound_height(settings, seed, episode):
    """Nominal crest height in metres. Channel 4 is independent of material and layout."""
    low, high = settings["mound_height_m"]
    fraction = (_draw(seed, episode, 4) >> 8) / (1 << 24)
    return low + fraction * (high - low)


@lru_cache(maxsize=4096)
def _wedge_factors(rake_deg, interface_deg, friction_deg):
    if not (0 < rake_deg <= 90 and 0 <= interface_deg < 90 and 0 <= friction_deg < 90):
        raise ValueError("Invalid rake or friction angle for the flat-blade wedge.")
    # For smooth vertical blades in frictionless soil every beta minimises N_gamma.
    # The minimum cohesive capacity is reached at beta = 45 degrees (Rankine limit).
    if (rake_deg, interface_deg, friction_deg) == (90., 0., 0.):
        return .5, 2., 1.
    rake, delta, phi = map(math.radians, (rake_deg, interface_deg, friction_deg))
    cot_rake = 1 / math.tan(rake)
    cs, sn = math.cos(rake + delta), math.sin(rake + delta)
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
    ng, nc, nq = _wedge_factors(rake, settings["interface_friction_deg"], soil.friction_deg)
    return settings["blade_width_m"] * depth_m * (
        soil.density_kg_m3 * settings["gravity_m_s2"] * depth_m * ng
        + soil.cohesion_pa * nc + settings["surcharge_pa"] * nq)


def reaction_components(settings, rake_deg=None):
    """Soil-on-blade unit components: opposing horizontal travel, signed UP on a level surface."""
    rake = settings["rake_deg"] if rake_deg is None else rake_deg
    theta = math.radians(rake + settings["interface_friction_deg"])
    return math.sin(theta), -math.cos(theta)


def wedge_factors_batch(settings, friction_deg):
    """Per-lane (N_gamma,N_c,N_q). Cache once when assigning each episode's soil."""
    import torch

    # Use double precision for slip-plane selection to agree with Unity's System.Math,
    # including nearby candidate angles that yield nearly identical force coefficients.
    phi = torch.deg2rad(friction_deg.double()).unsqueeze(-1)
    beta = torch.deg2rad(torch.arange(1, 90, dtype=phi.dtype, device=phi.device))
    rake = math.radians(settings["rake_deg"])
    theta = rake + math.radians(settings["interface_friction_deg"])
    cot_beta = 1 / torch.tan(beta)
    cot_slip = 1 / torch.tan(beta + phi)
    denominator = math.cos(theta) + math.sin(theta) * cot_slip
    ng = (1 / math.tan(rake) + cot_beta) / (2 * denominator)
    ng = ng.masked_fill(denominator <= 1e-8, math.inf)
    nc = (1 + cot_beta * cot_slip) / denominator
    # Input ranges are checked by load_settings, outside the CUDA physics loop.
    index = ng.argmin(dim=-1, keepdim=True)
    if settings["rake_deg"] == 90. and settings["interface_friction_deg"] == 0.:
        index = torch.where(phi == 0, 44, index)
    ng = ng.gather(-1, index).squeeze(-1).to(friction_deg.dtype)
    nc = nc.gather(-1, index).squeeze(-1).to(friction_deg.dtype)
    return ng, nc, 2 * ng


def cutting_force_batch_n(settings, depth_m, cohesion_pa, friction_deg, density_kg_m3, *, factors=None):
    """Batched resultant. An (environments, strips) depth integrates equal widths along the blade."""
    ng, nc, nq = factors if factors is not None else wedge_factors_batch(settings, friction_deg)
    d = depth_m.clamp_min(0)
    if d.ndim == 2:
        quadratic = density_kg_m3 * settings["gravity_m_s2"] * ng
        linear = cohesion_pa * nc + settings["surcharge_pa"] * nq
        return settings["blade_width_m"] * (quadratic * d.square().mean(1) + linear * d.mean(1))
    return settings["blade_width_m"] * d * (
        density_kg_m3 * settings["gravity_m_s2"] * d * ng + cohesion_pa * nc + settings["surcharge_pa"] * nq)
