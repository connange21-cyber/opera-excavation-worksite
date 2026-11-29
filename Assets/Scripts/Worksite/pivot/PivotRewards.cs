using System.Globalization;
using UnityEngine;

public sealed partial class WorksiteStageEpisode
{
    const float TeethReleaseSeconds = .2f;
    const float SideTiltStartDegrees = 10f, SideTiltFullDegrees = 30f;
    const float SideTiltMaxPenaltyPerSecond = 1f;
    float initialBearing, lastHeading, supportedTurn, restingFrontHeight, rearStartHeight;
    float teethClearSeconds = TeethReleaseSeconds;
    bool rearSupportedPreviously;

    // Establish the heading after settling; a pivot expert called by a manager retains its actual destination.
    void SetEpisodeGoal()
    {
        Vector3 target = site.TravelTarget;
        if (!string.IsNullOrEmpty(pivotGoal) && pivotGoal != "native")
        {
            Vector3 position = Rig.Chassis.position;
            Vector3 offset = target - position;
            float radius = new Vector2(offset.x, offset.z).magnitude;
            float nativeError = Mathf.DeltaAngle(Rig.Heading, Mathf.Atan2(offset.x, offset.z) * Mathf.Rad2Deg);
            float angle;
            if (pivotGoal == "near" || pivotGoal == "medium")
            {
                float limit = pivotGoal == "near" ? 30f : 65f;
                angle = Mathf.Sign(nativeError) * Mathf.Lerp(12f, limit, Mathf.InverseLerp(12f, 180f, Mathf.Abs(nativeError)));
            }
            else angle = float.Parse(pivotGoal, CultureInfo.InvariantCulture);
            float radians = (Rig.Heading + angle) * Mathf.Deg2Rad;
            target.x = position.x + radius * Mathf.Sin(radians);
            target.z = position.z + radius * Mathf.Cos(radians);
        }
        site.SetTravelTarget(target);
    }

    internal static float PivotSideTiltPenalty(float tiltDegrees, float dt)
    {
        if (!float.IsFinite(tiltDegrees)) return 0f;
        float fraction = Mathf.InverseLerp(SideTiltStartDegrees, SideTiltFullDegrees, Mathf.Abs(tiltDegrees));
        return fraction * SideTiltMaxPenaltyPerSecond * dt;
    }

    float PivotReward(float dt)
    {
        bool teeth = Rig.BucketTeethGrounded;
        bool rearTouch = Rig.BucketRearGrounded && !teeth;
        bool appoTurn = phase == 2 && !string.IsNullOrEmpty(pivotGoal);
        float contactReward = rearTouch && !metrics.pivot_rear_contact && phase <= 2 ? 1f : 0f;
        if (appoTurn) contactReward *= .05f;
        metrics.pivot_rear_contact |= rearTouch;
        metrics.pivot_rear_contact_reward += contactReward;
        if (teeth)
        {
            if (teethClearSeconds + .0001f >= TeethReleaseSeconds)
                metrics.pivot_edge_contacts++;
            teethClearSeconds = 0f;
        }
        else
        {
            teethClearSeconds = Mathf.Min(TeethReleaseSeconds, teethClearSeconds + dt);
        }

        // Retain the lift measurement in episodes.csv for comparing physical behaviour.
        bool onRear = Rig.BucketRearOnlySupported;
        float frontHeight = Rig.FrontTrackHeight;
        if (onRear && !rearSupportedPreviously)
            rearStartHeight = Mathf.Max(restingFrontHeight, frontHeight);
        if (onRear && Rig.FrontRaised)
            metrics.peak_lift_m = Mathf.Max(metrics.peak_lift_m, frontHeight - rearStartHeight);
        bool rearTurnInterval = onRear && rearSupportedPreviously;
        rearSupportedPreviously = onRear;

        if (phase == 1)
        {
            if (rearTouch) Complete("rear_contact");
            return contactReward;
        }
        // Both ends of a credited rotation interval must have rear-only ground support.
        float previousError = Mathf.Abs(Mathf.DeltaAngle(lastHeading, site.PivotGoalYaw));
        lastHeading = Rig.Heading;
        float error = metrics.bearing_error_deg;
        float initialError = Mathf.Abs(initialBearing);
        float previousTurn = supportedTurn;
        bool turnedOnRear = UpdateRearTurn(ref supportedTurn, initialError, previousError, error, rearTurnInterval);
        metrics.pivot_supported_turn_deg = supportedTurn;
        float scale = Mathf.Max(initialError, AngularTolerance);
        float reward = (supportedTurn - previousTurn) / scale;
        if (phase == 2)
        {
            metrics.phase_score = supportedTurn / scale;
            if (turnedOnRear) Complete("turned_to_target");
            if (appoTurn) return contactReward + .05f * (supportedTurn - previousTurn) + (turnedOnRear ? 1f : 0f);
            return contactReward + reward;
        }
        // 2-3 착지·정지. 목표 방향에 맞춘 차체가 접지 후 안정된 상태를 유지하면 성공한다.
        bool aligned = turnedOnRear && PivotLanded(Rig, startPosition);
        held = aligned ? held + dt : 0f;
        if (held + .0001f >= HoldSeconds) { Complete("aligned_landed"); reward += 1f; }
        return reward;
    }

    internal static bool UpdateRearTurn(ref float supportedTurn, float initialError, float previousError,
                                        float error, bool rearTurnInterval)
    {
        float reduction = previousError - error;
        if (!rearTurnInterval) reduction = Mathf.Min(0f, reduction);
        supportedTurn = Mathf.Clamp(supportedTurn + reduction, 0f, Mathf.Max(0f, initialError - error));
        return error <= AngularTolerance && supportedTurn > 0f && supportedTurn + AngularTolerance + .0001f >= initialError;
    }

    internal static bool PivotLanded(BucketPivotArea rig, Vector3 startPosition)
    {
        return rig.GroundedCount == 6 && !rig.BucketGrounded &&
            rig.Chassis.linearVelocity.magnitude <= .15f && Mathf.Abs(rig.Chassis.angularVelocity.y * Mathf.Rad2Deg) <= 2f &&
            Vector3.ProjectOnPlane(rig.Chassis.position - startPosition, Vector3.up).sqrMagnitude <= 1f;
    }
}
