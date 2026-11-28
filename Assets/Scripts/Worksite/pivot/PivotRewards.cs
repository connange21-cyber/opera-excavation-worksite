using UnityEngine;

public sealed partial class WorksiteStageEpisode
{
    const float LiftRewardHeight = .30f;
    float initialBearing, lastHeading, supportedTurn, restingClearance, lastTurnScore;
    bool supportedPreviously;

    float PivotReward(float dt)
    {
        float error = metrics.bearing_error_deg;
        // 2-1 버킷 지지 들기. 앞 궤도가 들린 상태에서 새로 달성한 최대 높이에 보상한다.
        bool supported = Rig.FrontRaised && Rig.BucketGrounded;
        float reward = 0f;
        if (supported)
        {
            float peak = Mathf.Max(metrics.peak_lift_m, Rig.FrontClearance - restingClearance);
            reward += .25f * (Mathf.Clamp01(peak / LiftRewardHeight) - Mathf.Clamp01(metrics.peak_lift_m / LiftRewardHeight));
            metrics.peak_lift_m = peak;
            if (supportedPreviously) supportedTurn += Mathf.DeltaAngle(lastHeading, Rig.Heading);
        }
        supportedPreviously = supported;
        lastHeading = Rig.Heading;
        if (phase == 1)
        {
            metrics.phase_score = Mathf.Clamp01(metrics.peak_lift_m / LiftRewardHeight);
            if (metrics.phase_score >= 1f) Complete("front_lifted");
            return reward;
        }
        // 2-2 하부 차체 회전. 버킷을 지지해 실제로 회전하며 목표 방위 오차를 줄여야 한다.
        float initialError = Mathf.Abs(initialBearing);
        float turnScore = initialError <= AngularTolerance ? (error <= AngularTolerance ? 1f : 0f)
            : Mathf.Clamp01(Mathf.Min(initialError - error, Mathf.Sign(initialBearing) * supportedTurn) / initialError);
        reward += turnScore - lastTurnScore;
        lastTurnScore = turnScore;
        bool usedBucket = Mathf.Abs(initialBearing) <= AngularTolerance ||
            Mathf.Sign(initialBearing) * supportedTurn >= .5f * Mathf.Abs(initialBearing);
        if (phase == 2)
        {
            metrics.phase_score = turnScore;
            if (error <= AngularTolerance && turnScore >= 1f - AngularTolerance / Mathf.Max(AngularTolerance, initialError))
                Complete("turned_to_target");
            return reward;
        }
        // 2-3 착지·정지. 목표 방향에 맞춘 차체가 접지 후 안정된 상태를 유지하면 성공한다.
        bool settled = Rig.GroundedCount == 6 && !Rig.BucketGrounded &&
            Rig.Chassis.linearVelocity.magnitude <= .15f && Mathf.Abs(Rig.Chassis.angularVelocity.y * Mathf.Rad2Deg) <= 2f;
        bool aligned = error <= AngularTolerance && usedBucket && settled &&
            Vector3.ProjectOnPlane(Rig.Chassis.position - startPosition, Vector3.up).sqrMagnitude <= 1f;
        held = aligned ? held + dt : 0f;
        if (held + .0001f >= HoldSeconds) { Complete("aligned_landed"); reward += 1f; }
        return reward;
    }
}
