using UnityEngine;

public sealed partial class WorksiteStageEpisode
{
    public const float ScoopFillRatio = .8f, LiftHeight = .15f;
    float lastCut, lastLoad, lastLift, initialAim, bestAim, minimumLoadedTipY;
    bool alignmentFinished;

    float ScoopReward(float dt, float totalPayload, bool actionBoundary)
    {
        // A 4B worker always runs the entire learned scoop to prepare a real load.
        int scoopPhase = NeedsScoop ? WorksiteJob.PhaseNames("scoop").Length : phase;
        float aim = BucketAim();
        float capacity = site.BucketVolumeM3;
        float reward = 0f;
        // 4A-1 빈 버킷 정렬. 처음 절토부를 향하며 줄인 각도 오차만 보상한다.
        if (!alignmentFinished && totalPayload <= .001f)
        {
            float nextBest = Mathf.Min(bestAim, aim);
            reward += .15f * (bestAim - nextBest) / 180f;
            bestAim = nextBest;
            alignmentFinished = aim <= AngularTolerance;
        }
        bool empty = totalPayload <= .001f;
        if (!empty) alignmentFinished = true;
        if (scoopPhase == 1)
        {
            metrics.phase_score = initialAim <= AngularTolerance ? 1f :
                Mathf.Clamp01((initialAim - bestAim) / (initialAim - AngularTolerance));
            bool alignedAtRest = empty && aim <= AngularTolerance &&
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
