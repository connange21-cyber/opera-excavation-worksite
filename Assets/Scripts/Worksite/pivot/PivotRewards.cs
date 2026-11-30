using System.Globalization;
using UnityEngine;

public sealed partial class WorksiteStageEpisode
{
    internal const float FeeHeadingTolerance = .5f, FeeHeadingHoldSeconds = 2f;
    const float TeethReleaseSeconds = .2f;
    const float SideTiltStartDegrees = 10f, SideTiltFullDegrees = 30f;
    const float SideTiltMaxPenaltyPerSecond = 1f;
    const float SimpleTurnAngleDegrees = .5f, SimpleTurnHoldSeconds = 2f, SimpleTurnTeethPenaltyPerSecond = .1f;
    float initialBearing, lastHeading, supportedTurn, restingFrontHeight, rearStartHeight;
    float? previousFeeHeadingError;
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

    float SimpleTurnReward(float dt)
    {
        bool alignedAndStopped = metrics.bearing_error_deg <= SimpleTurnAngleDegrees && ChassisStopped();
        held = alignedAndStopped ? held + dt : 0f;
        if (held + .0001f < SimpleTurnHoldSeconds) return 0f;
        Complete("turned_to_target");
        return 1f;
    }

    float FeeHeadingReward(float dt, float signedBearing, bool hasBearing)
    {
        if (!hasBearing)
        {
            metrics.heading_hold_s = 0f;
            return 0f;
        }
        float error = metrics.bearing_error_deg;
        if (!previousFeeHeadingError.HasValue) metrics.initial_bearing_deg = initialBearing = signedBearing;
        float progress = (previousFeeHeadingError.GetValueOrDefault(error) - error) /
                         Mathf.Max(Mathf.Abs(initialBearing), FeeHeadingTolerance);
        previousFeeHeadingError = error;

        // Integration and pose conversion use the same float tolerances in Isaac.
        metrics.heading_hold_s = error <= FeeHeadingTolerance + .00001f ? metrics.heading_hold_s + dt : 0f;
        if (metrics.heading_hold_s + .00001f < FeeHeadingHoldSeconds) return progress;
        Complete("heading_aligned");
        return progress + 1f;
    }

    void RecordPivotEdgeContact(bool teeth, float dt)
    {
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
        RecordPivotEdgeContact(teeth, dt);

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
        // Bucket-assisted turning requires continuous rear support. FEE track turns can also make progress.
        float previousError = Mathf.Abs(Mathf.DeltaAngle(lastHeading, site.PivotGoalYaw));
        lastHeading = Rig.Heading;
        float error = metrics.bearing_error_deg;
        float initialError = Mathf.Abs(initialBearing);
        float previousTurn = supportedTurn;
        bool trackTurn = site.FeeEnabled && site.AppliedDrive >= BucketPivotArea.TrackLeft;
        bool turnedOnRear = UpdateRearTurn(ref supportedTurn, initialError, previousError, error, rearTurnInterval || trackTurn);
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
