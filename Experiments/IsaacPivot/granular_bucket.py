"""Bucket-local geometry for counting and releasing loose clods in the isolated soil test.

Positions are in metres. The bucket pose is its rigid link frame, not its centre of mass.
Use either world or environment-local coordinates consistently on both sides of a transform.
"""

from math import cos, radians, sin

import torch

from .asset_model import REAR, TOOTH_TILT_DEG


# The last segment bridges the measured wear plate and the cutting tip for volume counting.
# The opposite face is the open mouth: the straight line from the rear rim to the tip.
_PROFILE = (*((x, -z) for x, z in REAR), (1.2300036, 0.0))
_RIM_X, _RIM_Z = _PROFILE[0]
_TIP_X, _TIP_Z = _PROFILE[-1]
_MOUTH_SLOPE = (_TIP_Z - _RIM_Z) / (_TIP_X - _RIM_X)
_SLOPES = [(bz - az) / (bx - ax) for (ax, az), (bx, bz) in zip(_PROFILE, _PROFILE[1:])]
_INTERCEPTS = [z - m * x for (x, z), m in zip(_PROFILE, _SLOPES)]
_HALF_WIDTH = 0.355 - 0.013  # Inner cheek face in asset_model.py.


def rotate_bucket_vectors(points, quat, inverse=False):
    """Rotate per-environment vectors or batches of vectors by unit WXYZ quaternions."""
    if points.ndim == quat.ndim + 1:
        quat = quat.unsqueeze(-2)
    scalar, axis = quat[..., :1], quat[..., 1:]
    twice_cross = 2 * torch.linalg.cross(axis, points, dim=-1)
    term = scalar * twice_cross
    return points + (-term if inverse else term) + torch.linalg.cross(axis, twice_cross, dim=-1)


def to_bucket_local(points, bucket_pos, bucket_quat):
    """Map positions shaped (E,3) or (E,P,3) into the corresponding bucket link."""
    origin = bucket_pos.unsqueeze(-2) if points.ndim == bucket_pos.ndim + 1 else bucket_pos
    return rotate_bucket_vectors(points - origin, bucket_quat, inverse=True)


def from_bucket_local(points, bucket_pos, bucket_quat):
    """Map positions in the bucket link back into the frame in which bucket_pos is given."""
    origin = bucket_pos.unsqueeze(-2) if points.ndim == bucket_pos.ndim + 1 else bucket_pos
    return rotate_bucket_vectors(points, bucket_quat) + origin


def inside_bucket(local_points):
    """Count grain centres on the inside of the rear shell, both cheeks, and the open rim."""
    x, y, z = local_points.unbind(-1)
    # Each segment bounds the convex cavity from above. Taking the lowest bound follows
    # the curved shell, so a grain resting on its exterior cannot count as bucket payload.
    roof = (x.unsqueeze(-1) * x.new_tensor(_SLOPES) + x.new_tensor(_INTERCEPTS)).amin(dim=-1)
    mouth = _RIM_Z + _MOUTH_SLOPE * (x - _RIM_X)
    return (x >= _RIM_X) & (x <= _TIP_X) & (y.abs() <= _HALF_WIDTH) & (z >= mouth) & (z <= roof)


def spawn_at_mouth(lateral, radius=0.10):
    """Emit outside the rim, just past the teeth. Physical motion must carry the centre inside."""
    if not 0 < radius <= 0.12:
        raise ValueError("Grain radius must fit the tested tooth-to-shell opening (0 < r <= 0.12 m).")
    lateral = torch.as_tensor(lateral)
    if not lateral.is_floating_point():
        lateral = lateral.float()
    angle = radians(TOOTH_TILT_DEG)
    # Start at the open-side corner of the teeth. Leave room on the open side for
    # the full clod and a little room behind the tooth ends so a curled bucket can catch it.
    heel_offset = 0.125 + 0.65 * radius
    face_offset = 0.060 + radius + 0.025
    x = 1.10 - cos(angle) * heel_offset - sin(angle) * face_offset
    z = 0.09 + sin(angle) * heel_offset - cos(angle) * face_offset
    available = _HALF_WIDTH - radius - 0.005
    return torch.stack((torch.full_like(lateral, x), lateral.clamp(-available, available),
                        torch.full_like(lateral, z)), dim=-1)


def tooth_loading_sites(lateral, radius):
    """A dislodged clod clears the open heel of a tooth as it feeds the bucket.

    In the tooth-box frame, negative X is the heel and negative Z the working
    face. Their common corner has a circular sphere-clearance arc. Use its
    bisector, outside both steel and the mouth polygon.
    """
    c, s = cos(radians(TOOTH_TILT_DEG)), sin(radians(TOOTH_TILT_DEG))
    arc = (radius + .005) / 2**.5
    along, normal = -.125 - arc, -.060 - arc
    x, z = 1.10 + c * along + s * normal, .09 - s * along + c * normal
    margin = _HALF_WIDTH - radius - .005
    return torch.stack((torch.full_like(lateral, x), lateral.clamp(-margin, margin),
                        torch.full_like(lateral, z)), dim=-1)
