"""Unity ExcavationWorksite.Observe for the 2-2 virtual-goal pivot stage.

World and chassis vectors follow the Isaac asset convention (+X forward, +Y
left, +Z up). Unity vectors read as (right, up, forward) = (-y, z, x).
Angular velocity is axial, so Unity's positive yaw rate is -Isaac world wz.
Joint states and target angles use the Unity joint signs in [boom, arm,
bucket, swing] order, expressed in radians or rad/s. All tensors are batched.
"""

import math

import torch


OBSERVATION_COUNT = 158


def delta_angle(angle):
    """Unity Mathf.DeltaAngle(0, angle), in radians, including +pi at the tie."""
    angle = torch.remainder(angle, 2 * math.pi)
    return torch.where(angle > math.pi, angle - 2 * math.pi, angle)


def heading(base_quat):
    """Clockwise Unity heading from the chassis forward vector, in radians."""
    w, x, y, z = base_quat.unbind(-1)
    return torch.atan2(-2 * (x * y + w * z), 1 - 2 * (y * y + z * z))


def marker_heading_error(position, base_quat, target, *, undefined=math.pi):
    """Signed clockwise angle from the horizontal track axis to the current marker, in radians."""
    dx, dy = (target[:, :2] - position[:, :2]).unbind(-1)
    w, x, y, z = base_quat.unbind(-1)
    forward_x = 1 - 2 * (y.square() + z.square())
    forward_y = 2 * (x * y + w * z)
    angle = torch.atan2(forward_y * dx - forward_x * dy, forward_x * dx + forward_y * dy)
    # Observations use Unity's 180° sentinel; shaping can request a missing sample.
    return torch.where(dx.square() + dy.square() > 1e-12, angle, undefined)


def _to_local(quat, vector):
    # Isaac quaternions are wxyz, local-to-world. Apply the inverse to a world vector.
    imaginary = -quat[:, 1:]
    twice_cross = 2 * torch.linalg.cross(imaginary, vector)
    return vector + quat[:, :1] * twice_cross + torch.linalg.cross(imaginary, twice_cross)


def observe(*, base_position, base_quat, linear_velocity, angular_velocity,
            goal_position, cut_center, tip_position, start_position,
            start_heading, goal_heading, joint_position, joint_velocity,
            joint_target, swing_command, drive, grounded_count, bucket_grounded,
            front_raised, front_clearance, elapsed, episode_seconds, rear_turn,
            hold_seconds, machine_quat=None, cut_width=2.9, payload_fraction=None,
            pivot_heading=None):
    """Return [num_envs, 158] in the order read by the Unity pivot checkpoint.

    Positions are world XYZ in meters, quats wxyz, velocities world m/s or rad/s.
    All scalar signals have shape [num_envs], except episode_seconds and cut_width
    which can be positive Python scalars. The signed drive is the applied command
    (+1 forward, -1 reverse), never the sampled command before the interlock.
    start_heading and goal_heading are fixed clockwise radians captured after
    settling. rear_turn is credited angular progress (radians), hold_seconds the
    consecutive time at the landed-and-aligned condition. Unity caches its
    pivot heading in FixedUpdate before PhysX advances, while the drive and grid
    read the live pose. A substep-aware backend can pass that earlier clockwise
    angle as pivot_heading; otherwise all features use the latest physics pose.

    The native A center and the curriculum-adjusted travel goal can be distinct.
    As in the Unity navigation layout, B, both volume scalars, and all voxel
    volumes are zero. A rigid-plane surrogate has no payload; a caller modeling
    soil can provide measured payload / bucket capacity via payload_fraction.
    """
    out = base_position.new_zeros((base_position.shape[0], OBSERVATION_COUNT))
    yaw = heading(base_quat)
    to_goal = goal_position - base_position
    flat_goal = torch.cat((to_goal[:, :2], torch.zeros_like(to_goal[:, 2:3])), dim=1)
    distance = torch.linalg.vector_norm(flat_goal[:, :2], dim=1)
    local_goal = _to_local(base_quat, flat_goal)
    velocity = _to_local(base_quat, linear_velocity)
    yaw_rate = -angular_velocity[:, 2]
    live_bearing = torch.atan2(-to_goal[:, 1], to_goal[:, 0])
    live_error = torch.where(distance > .2, live_bearing - yaw, 0.)

    # StraightDriveTraining.Observe [0..7]. The bearing follows the target as the chassis moves.
    out[:, 0] = local_goal[:, 0] / 4
    out[:, 1] = -local_goal[:, 1] / 4
    out[:, 2] = live_error.sin()
    out[:, 3] = live_error.cos()
    out[:, 4] = velocity[:, 0] / .6
    out[:, 5] = -velocity[:, 1] / .6
    out[:, 6] = yaw_rate
    out[:, 7] = drive

    # BucketPivotTraining.Observe [8..37]. This error uses a fixed heading reference.
    cached_yaw = yaw if pivot_heading is None else pivot_heading
    pivot_error = goal_heading - cached_yaw
    initial_error = delta_angle(goal_heading - start_heading)
    world_up = torch.zeros_like(base_position)
    world_up[:, 2] = 1
    local_up = _to_local(base_quat, world_up)
    out[:, 8] = (3 * pivot_error.sin()).clamp(-1., 1.)
    out[:, 9] = pivot_error.cos()
    out[:, 10] = distance / 10
    out[:, 11] = yaw_rate.clamp(-1., 1.)
    out[:, 12] = (-velocity[:, 1]).clamp(-1., 1.)
    out[:, 13] = velocity[:, 0].clamp(-1., 1.)
    out[:, 14] = -local_up[:, 1]
    out[:, 15] = local_up[:, 0]
    out[:, 16] = grounded_count / 6
    out[:, 17] = bucket_grounded
    out[:, 18] = front_raised
    out[:, 19] = front_clearance.clamp(-1., 1.)
    out[:, 20] = (elapsed / 35).clamp(0., 1.)  # PivotDriveManagerArea.PivotSeconds
    out[:, 21] = rear_turn / initial_error.abs().clamp_min(math.radians(5))
    out[:, 22] = (hold_seconds / .5).clamp(0., 1.)
    norm_joint = delta_angle(joint_position) / math.pi
    out[:, 23:27] = norm_joint
    out[:, 27:31] = (joint_velocity / math.radians(30)).clamp(-1., 1.)
    out[:, 31:35] = (delta_angle(joint_target - joint_position) / math.radians(45)).clamp(-1., 1.)
    out[:, 35] = delta_angle(cached_yaw - start_heading) / math.pi
    out[:, 36] = initial_error / math.pi
    out[:, 37] = torch.linalg.vector_norm((base_position - start_position)[:, :2], dim=1) / 2.5

    # DigFillTrainingAgent.WriteObservations [38..61] and ExcavationWorksite swing override.
    joints = out[:, 38:50].view(-1, 4, 3)
    joints[:, :, 0] = norm_joint
    joints[:, :, 1] = (joint_velocity / 3).clamp(-1., 1.)
    joints[:, :, 2] = (joint_target / math.pi).clamp(-1., 1.)
    out[:, 49] = swing_command
    tip_to_a = _to_local(base_quat if machine_quat is None else machine_quat, cut_center - tip_position)
    out[:, 50] = -tip_to_a[:, 1] / 8
    out[:, 51] = tip_to_a[:, 2] / 8
    out[:, 52] = tip_to_a[:, 0] / 8
    if payload_fraction is not None:
        out[:, 56] = payload_fraction.clamp(0., 1.)
    out[:, 59] = (1 - elapsed / episode_seconds).clamp(0., 1.)

    # A's 4x4 cells [62..109] are world-axis-aligned. Unity world +X (Isaac -Y)
    # changes fastest, Unity world +Z (Isaac +X) changes once per row. Unlike
    # the tip transform this grid uses yaw only, even when the chassis tilts.
    cell = torch.arange(16, device=out.device)
    right = ((cell % 4).to(out.dtype) - 1.5) * .25
    forward = ((cell // 4).to(out.dtype) - 1.5) * .25
    width = torch.as_tensor(cut_width, dtype=out.dtype, device=out.device).reshape(-1, 1)
    center = cut_center - base_position
    dx = center[:, :1] + forward * width
    dy = center[:, 1:2] - right * width
    sin, cos = yaw.sin()[:, None], yaw.cos()[:, None]
    grid = out[:, 62:110].view(-1, 16, 3)
    grid[:, :, 0] = (-dx * sin - dy * cos) / 8
    grid[:, :, 1] = (dx * cos - dy * sin) / 8
    return out
