public sealed partial class WorksiteStageEpisode
{
    // 3-1 이동 정책 선택. 상위 정책이 drive 또는 pivot을 골라 목표 근처에 정차하면 성공한다.
    float MoveReward(float dt)
    {
        if (!ParkedForHold(dt)) return 0f;
        Complete("parked");
        return 1f;
    }
}
