using UnityEngine;

public sealed partial class WorksiteStageEpisode
{
    const float LiftRewardHeight = .30f;
    const float RearTouchBonus = .05f, TeethTouchPenalty = .05f, TeethReleaseSeconds = .2f;
    float initialBearing, lastHeading, supportedTurn, restingFrontHeight, rearStartHeight;
    float teethClearSeconds = TeethReleaseSeconds;
    bool rearSupportedPreviously, raisedOnRearPreviously;

    float PivotReward(float dt)
    {
        float reward = 0f;
        bool teeth = Rig.BucketTeethGrounded;
        if (teeth)
        {
            // 물리 틱마다 또는 접점이 잠시 떨릴 때마다 같은 접촉을 다시 벌주지 않는다.
            if (teethClearSeconds + .0001f >= TeethReleaseSeconds)
            {
                reward -= TeethTouchPenalty;
                metrics.pivot_edge_penalty -= TeethTouchPenalty;
                metrics.pivot_edge_contacts++;
            }
            teethClearSeconds = 0f;
        }
        else
        {
            teethClearSeconds = Mathf.Min(TeethReleaseSeconds, teethClearSeconds + dt);
            if (Rig.BucketRearGrounded && !metrics.pivot_rear_contact)
            {
                reward += RearTouchBonus;
                metrics.pivot_rear_contact_reward = RearTouchBonus;
                metrics.pivot_rear_contact = true;
            }
        }

        // 2-1: 뒷면 지지가 시작된 높이부터 센다. 날로 먼저 들어 올린 높이를 가져올 수 없다.
        bool onRear = Rig.BucketRearOnlySupported;
        bool raisedOnRear = onRear && Rig.FrontRaised;
        // A depression under the front tracks changes clearance even when the chassis stays still.
        float frontHeight = Rig.FrontTrackHeight;
        if (onRear && !rearSupportedPreviously)
            rearStartHeight = Mathf.Max(restingFrontHeight, frontHeight);
        if (raisedOnRear)
        {
            float peak = Mathf.Max(metrics.peak_lift_m, frontHeight - rearStartHeight);
            reward += .25f * (Mathf.Clamp01(peak / LiftRewardHeight) - Mathf.Clamp01(metrics.peak_lift_m / LiftRewardHeight));
            metrics.peak_lift_m = peak;
        }
        bool rearTurnInterval = raisedOnRear && raisedOnRearPreviously;
        raisedOnRearPreviously = raisedOnRear;
        rearSupportedPreviously = onRear;
        float previousError = Mathf.Abs(Mathf.DeltaAngle(lastHeading, site.PivotGoalYaw));
        lastHeading = Rig.Heading;
        if (phase == 1)
        {
            metrics.phase_score = Mathf.Clamp01(metrics.peak_lift_m / LiftRewardHeight);
            if (metrics.phase_score >= 1f) Complete("front_lifted");
            return reward;
        }
        // 2-2: 두 물리 틱 모두 뒷면으로 지지한 구간의 실제 방위 오차 감소량만 더한다.
        // 착지 등으로 이미 얻은 정렬을 잃으면 그만큼만 회전 실적에서 빠진다.
        float error = metrics.bearing_error_deg;
        float initialError = Mathf.Abs(initialBearing);
        float previousTurn = supportedTurn;
        bool turnedOnRear = UpdateRearTurn(ref supportedTurn, initialError, previousError, error, rearTurnInterval);
        float scale = Mathf.Max(initialError, AngularTolerance);
        reward += (supportedTurn - previousTurn) / scale;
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
