using UnityEngine;

public sealed partial class WorksiteStageEpisode
{
    const float TeethReleaseSeconds = .2f;
    float initialBearing, lastHeading, supportedTurn, restingFrontHeight, rearStartHeight;
    float teethClearSeconds = TeethReleaseSeconds;
    bool rearSupportedPreviously;

    float PivotReward(float dt)
    {
        bool teeth = Rig.BucketTeethGrounded;
        bool rearTouch = Rig.BucketRearGrounded && !teeth;
        metrics.pivot_rear_contact |= rearTouch;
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
            if (!rearTouch) return 0f;
            metrics.pivot_rear_contact_reward = 1f;
            Complete("rear_contact");
            return 1f;
        }
        // Both ends of a credited rotation interval must have rear-only ground support.
        float previousError = Mathf.Abs(Mathf.DeltaAngle(lastHeading, site.PivotGoalYaw));
        lastHeading = Rig.Heading;
        float error = metrics.bearing_error_deg;
        float initialError = Mathf.Abs(initialBearing);
        float previousTurn = supportedTurn;
        bool turnedOnRear = UpdateRearTurn(ref supportedTurn, initialError, previousError, error, rearTurnInterval);
        float scale = Mathf.Max(initialError, AngularTolerance);
        float reward = (supportedTurn - previousTurn) / scale;
        if (phase == 2)
        {
            metrics.phase_score = supportedTurn / scale;
            if (turnedOnRear) Complete("turned_to_target");
            return reward;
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
