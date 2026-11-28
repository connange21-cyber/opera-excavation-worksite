using UnityEngine;

public sealed partial class WorksiteStageEpisode
{
    public const float DumpFraction = .70f;
    float sourceAtDumpStart, retainedAtStart, priorDelivery;

    float DumpReward()
    {
        // 4B-1 절토부 흙 전달량. 성토부에 새로 남은 절토부 출처 흙을 계산한다.
        float fraction = Mathf.Clamp01((metrics.deposited_a_m3 - retainedAtStart) / sourceAtDumpStart);
        float gain = fraction - priorDelivery;
        priorDelivery = fraction;
        if (phase == 1) metrics.phase_score = Mathf.Clamp01(fraction / DumpFraction);
        // 4B-2 목표 성토량 달성. 시작 적재량의 70%를 성토부에 남기면 종료 보상을 준다.
        if (fraction + RatioEpsilon >= DumpFraction)
        {
            Complete("source_retained_in_B");
            if (phase == 2) gain += 1f;
        }
        return gain;
    }
}
