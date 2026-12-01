using UnityEngine;

public sealed partial class WorksiteStageEpisode
{
    public const float DumpFraction = .70f;
    public const float DumpApproachMaxReward = .30f;
    float sourceAtDumpStart, retainedAtStart, priorDelivery;
    float initialDumpDistance, bestDumpDistance;

    // Carry over the loaded 4A pose, the actual A payload, and the soil already in B.
    void BeginDump(float sourceM3, float retainedM3)
    {
        NeedsScoop = false;
        elapsed = held = 0f;
        sourceAtDumpStart = metrics.start_dump_load_m3 = sourceM3;
        retainedAtStart = retainedM3;
        priorDelivery = 0f;
        if (site.FeeEnabled)
        {
            initialDumpDistance = bestDumpDistance = BoxDistance(Map.Tip.position, Map.FillZone);
            metrics.dump_approach_reward = 0f;
            metrics.peak_dump_entry_load_m3 = initialDumpDistance == 0f ? sourceM3 : 0f;
        }
        TargetZone(Map.FillZone);
    }

    float LoadedApproachReward()
    {
        float distance = BoxDistance(Map.Tip.position, Map.FillZone);
        float carriedM3 = metrics.payload_a_m3;
        if (distance == 0f)
            metrics.peak_dump_entry_load_m3 = Mathf.Max(metrics.peak_dump_entry_load_m3, carriedM3);
        if (distance >= bestDumpDistance) return 0f;

        float improvement = bestDumpDistance - distance;
        bestDumpDistance = distance; // An empty approach also uses up that stretch of the route.
        if (initialDumpDistance <= 1e-5f) return 0f;
        float gain = DumpApproachMaxReward * (improvement / initialDumpDistance)
                     * Mathf.Clamp01(carriedM3 / sourceAtDumpStart);
        metrics.dump_approach_reward += gain;
        return gain;
    }

    float DumpReward()
    {
        // 4B-1 절토부 흙 전달량. 성토부에 새로 남은 절토부 출처 흙을 계산한다.
        float fraction = Mathf.Clamp01((metrics.deposited_a_m3 - retainedAtStart) / sourceAtDumpStart);
        float gain = fraction - priorDelivery;
        priorDelivery = fraction;
        if (phase == 1) metrics.phase_score = Mathf.Clamp01(fraction / DumpFraction);
        if (site.FeeEnabled) gain += LoadedApproachReward();
        if (fraction + RatioEpsilon >= DumpFraction)
        {
            Complete("source_retained_in_B");
            if (site.FeeEnabled || phase == 2) gain += 1f;
        }
        return gain;
    }
}
