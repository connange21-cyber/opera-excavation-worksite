using UnityEngine;

public sealed partial class WorksiteStageEpisode
{
    float startDistance, prevDistance, prevTipDistance;

    float DriveReward(float dt)
    {
        // 1-1 절토부 접근. 차체와 버킷 끝이 절토부에 가까워진 만큼 보상하고, 멀어지면 차감한다.
        float distance = metrics.distance_m;
        float tipDistance = BoxDistance(Map.Tip.position, Map.DigZone);
        float reward = (prevDistance - distance + .25f * (prevTipDistance - tipDistance)) / Mathf.Max(1f, startDistance);
        prevTipDistance = tipDistance;
        prevDistance = distance;
        if (phase == 1)
        {
            metrics.phase_score = Mathf.Clamp01((startDistance - distance) / Mathf.Max(.001f, startDistance - ParkDistance));
            if (distance <= ParkDistance) Complete("approached");
            return reward;
        }

        // 1-2 접근 후 정차. 1-1의 거리 보상을 이어서 주고, 접지·정차를 유지하면 종료 보상을 준다.
        if (ParkedForHold(dt))
        {
            Complete("parked");
            reward += 1f;
        }
        return reward;
    }
}
