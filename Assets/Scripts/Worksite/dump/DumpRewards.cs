using UnityEngine;

public sealed partial class WorksiteStageEpisode
{
    public const float DumpFraction = .70f;
    float sourceAtDumpStart, retainedAtStart, priorDelivery;

    // Carry over the loaded 4A pose, the actual A payload, and the soil already in B.
    void BeginDump(float sourceM3, float retainedM3)
    {
        NeedsScoop = false;
        elapsed = held = 0f;
        sourceAtDumpStart = metrics.start_dump_load_m3 = sourceM3;
        retainedAtStart = retainedM3;
        priorDelivery = 0f;
        TargetZone(Map.FillZone);
    }

    float DumpReward()
    {
        // 4B-1 절토부 흙 전달량. 성토부에 새로 남은 절토부 출처 흙을 계산한다.
        float fraction = Mathf.Clamp01((metrics.deposited_a_m3 - retainedAtStart) / sourceAtDumpStart);
        float gain = fraction - priorDelivery;
        priorDelivery = fraction;
        if (phase == 1) metrics.phase_score = Mathf.Clamp01(fraction / DumpFraction);
        // FEE 4B-1 combines signed progress and the one-time delivery bonus.
        if (fraction + RatioEpsilon >= DumpFraction)
        {
            Complete("source_retained_in_B");
            if (site.FeeEnabled || phase == 2) gain += 1f;
        }
        return gain;
    }
}
