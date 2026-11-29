using UnityEngine;

public sealed partial class WorksiteStageEpisode
{
    public const float ScoopFillRatio = .8f, LiftHeight = .15f;
    const float AlignProgressPerDegree = .60f / 180f, AlignWorseningCostPerDegree = .12f / 180f;
    float lastCut, lastLoad, lastLift, initialAim, bestAim, previousAim, minimumLoadedTipY;
    Vector3 alignmentTargetAtStart;
    bool alignmentFinished;

    void MeasureScoopAlignment()
    {
        // 목표 방위만 시작 시점에 고정한다. 현재 스윙축에서 버킷 끝까지의 방향은 차체 평행이동에 불변이다.
        var heading = HorizontalFromSwingPivot(Map.Tip.position);
        var liveTarget = HorizontalFromSwingPivot(Map.DigZone.center);
        metrics.scoop_anchored_aim_deg = AlignmentAngle(heading, alignmentTargetAtStart);
        metrics.scoop_live_aim_deg = AlignmentAngle(heading, liveTarget);
        metrics.scoop_cut_radius_m = liveTarget.magnitude;
        // Ground contact jitters vertically even with the brake on. Check travel along the ground and body rotation.
        metrics.scoop_chassis_stopped = site.AppliedDrive == StraightDriveTraining.Brake && Rig.GroundedCount >= 4 &&
            Vector3.ProjectOnPlane(Rig.Chassis.linearVelocity, Vector3.up).magnitude <= StopSpeed &&
            Rig.Chassis.angularVelocity.magnitude * Mathf.Rad2Deg <= StopAngularSpeed;
    }

    // A vertical or zero-length projection has no bearing; Unity's Vector3.Angle would return zero.
    static float AlignmentAngle(Vector3 heading, Vector3 target) =>
        heading.sqrMagnitude > 1e-8f && target.sqrMagnitude > 1e-8f ? Vector3.Angle(heading, target) : 180f;

    float ScoopReward(float dt, float totalPayload, bool actionBoundary)
    {
        // A 4B worker always runs the entire learned scoop to prepare a real load.
        int scoopPhase = NeedsScoop ? WorksiteJob.PhaseNames("scoop").Length : phase;
        float capacity = site.BucketVolumeM3;
        float reward = 0f;
        bool empty = totalPayload <= .001f;
        if (scoopPhase == 1)
        {
            float aim = metrics.scoop_anchored_aim_deg;
            if (empty)
            {
                // 허용각 안의 미세한 움직임은 무시한다. 같은 각도를 다시 줄여도 보상을 중복 지급하지 않는다.
                float scoredAim = Mathf.Max(aim, AngularTolerance);
                float improvement = Mathf.Max(0f, Mathf.Max(bestAim, AngularTolerance) - scoredAim);
                float worsening = Mathf.Max(0f, scoredAim - Mathf.Max(previousAim, AngularTolerance));
                float gain = AlignProgressPerDegree * improvement;
                float penalty = -AlignWorseningCostPerDegree * worsening;
                reward += gain + penalty;
                metrics.scoop_aim_progress_reward += gain;
                metrics.scoop_aim_worsening_penalty += penalty;
                bestAim = Mathf.Min(bestAim, aim);
                previousAim = aim;
            }
            metrics.phase_score = initialAim <= AngularTolerance ? 1f :
                Mathf.Clamp01((initialAim - bestAim) / (initialAim - AngularTolerance));
            bool alignedAtRest = empty && metrics.scoop_live_aim_deg <= AngularTolerance &&
                DigFillTrainingMap.WithinDiggingReach(metrics.scoop_cut_radius_m) && metrics.scoop_chassis_stopped &&
                Mathf.Abs(Rig.SwingCommand) < .001f && Mathf.Abs(Rig.JointVelocity(3)) <= 2f;
            held = alignedAtRest ? held + dt : 0f;
            if (held + .0001f >= HoldSeconds)
            {
                Complete("empty_bucket_aligned");
                return reward + 1f;
            }
            else if (!empty) End = "loaded_before_alignment";
            return reward;
        }
        // Later digging phases credit the initial approach once, before cutting or loading.
        if (!empty) alignmentFinished = true;
        if (!alignmentFinished)
        {
            float aim = BucketAim();
            float nextBest = Mathf.Min(bestAim, aim);
            reward += .15f * (bestAim - nextBest) / 180f;
            bestAim = nextBest;
            alignmentFinished = aim <= AngularTolerance;
        }
        // 4A-2 절토량. 절토부의 순감소량을 버킷 용량으로 정규화한다.
        float cut = Mathf.Clamp01(metrics.cut_m3 / capacity);
        reward += .25f * (cut - lastCut);
        lastCut = cut;
        if (scoopPhase == 2)
        {
            metrics.phase_score = cut;
            if (cut + RatioEpsilon >= 1f) Complete("cut_target");
            return reward;
        }
        // 4A-3 적재량. 실제 버킷에 남은 절토부 출처 흙의 변화량을 보상한다.
        float load = Mathf.Clamp01(metrics.payload_a_m3 / capacity);
        reward += load - lastLoad;
        lastLoad = load;
        if (scoopPhase == 3)
        {
            metrics.phase_score = load;
            if (load + RatioEpsilon >= 1f) Complete("load_target");
            return reward;
        }
        // 4A-4 적재 상태 인양. 적재량 기준을 채운 뒤 올라온 버킷 끝 높이를 측정한다.
        float lift = 0f;
        bool loaded = load + RatioEpsilon >= ScoopFillRatio;
        if (loaded)
        {
            minimumLoadedTipY = Mathf.Min(minimumLoadedTipY, Map.Tip.position.y);
            lift = Mathf.Clamp01((Map.Tip.position.y - minimumLoadedTipY) / LiftHeight);
        }
        else minimumLoadedTipY = float.PositiveInfinity;
        reward += .35f * (lift - lastLift);
        lastLift = lift;
        if (scoopPhase == 4)
        {
            metrics.phase_score = lift;
            if (lift >= .999f) Complete("loaded_lift");
            return reward;
        }
        // 4A-5 인양 상태 유지. 적재량·높이를 충족한 채 지면과 떨어진 상태를 유지하면 성공한다.
        bool clear = Map.Tip.position.y >= Map.SurfaceY(Map.Tip.position) + .08f && !Rig.BucketGrounded;
        held = loaded && lift >= .999f && clear ? held + dt : 0f;
        if (held + .0001f < HoldSeconds) return reward;
        if (NeedsScoop)
        {
            // Start 4B at the actual loaded 4A pose. Provenance and terrain continue uninterrupted.
            if (!actionBoundary) return reward;
            NeedsScoop = false;
            elapsed = held = 0f;
            sourceAtDumpStart = metrics.start_dump_load_m3 = metrics.payload_a_m3;
            retainedAtStart = metrics.deposited_a_m3;
            priorDelivery = 0f;
            TargetZone(Map.FillZone);
            return 0f;
        }
        Complete("loaded_and_lifted");
        return reward + 1f;
    }
}
