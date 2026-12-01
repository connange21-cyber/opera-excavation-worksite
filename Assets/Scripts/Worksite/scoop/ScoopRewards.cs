using System.Collections.Generic;
using UnityEngine;

public sealed partial class WorksiteStageEpisode
{
    public const float ScoopFillRatio = .8f, LiftHeight = .15f;
    public const float ScoopRetentionSeconds = 2f;
    const float ScoopDeliveryLoadM3 = .045f;
    const float AlignProgressPerDegree = .60f / 180f, AlignWorseningCostPerDegree = .12f / 180f;
    float lastCut, lastLoad, lastLift, initialAim, bestAim, previousAim, minimumLoadedTipY;
    Vector3 alignmentTargetAtStart;
    bool alignmentFinished;
    ScoopRetentionWindow retention;

    // One instance per scoop episode. A sample represents the physics interval ending at End.
    public sealed class ScoopRetentionWindow
    {
        const float FullRewardM3 = .075f;
        readonly Queue<(double End, float VolumeM3)> samples = new();
        readonly float requiredLoadM3;
        double clearSeconds;
        float lowestTipY = float.PositiveInfinity, bestRetained;
        internal float BestRetained => bestRetained;

        public ScoopRetentionWindow(float requiredLoadM3 = .060f) => this.requiredLoadM3 = requiredLoadM3;

        public float Advance(float dt, float sourceM3, float tipY, bool clear, out bool success)
        {
            success = false;
            lowestTipY = sourceM3 > 0f ? Mathf.Min(lowestTipY, tipY) : float.PositiveInfinity;
            if (!clear || tipY - lowestTipY < LiftHeight * .999f)
            {
                clearSeconds = 0;
                samples.Clear();
                return 0f;
            }

            clearSeconds += dt;
            samples.Enqueue((clearSeconds, sourceM3));
            const double timeTolerance = 1e-6; // 100 steps of float 0.02 s span 2 s.
            if (clearSeconds + timeTolerance < ScoopRetentionSeconds) return 0f;
            double windowStart = clearSeconds - ScoopRetentionSeconds;
            while (samples.Count > 1 && samples.Peek().End <= windowStart + timeTolerance)
                samples.Dequeue();
            float minM3 = FullRewardM3;
            foreach (var sample in samples) minM3 = Mathf.Min(minM3, sample.VolumeM3);
            success = minM3 + RatioEpsilon * FullRewardM3 >= requiredLoadM3;
            float retained = minM3 / FullRewardM3;
            float gain = Mathf.Max(0f, retained - bestRetained);
            bestRetained = Mathf.Max(bestRetained, retained);
            return gain;
        }
    }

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
        // 4B setup and 4A-6 both score the full scoop before using the delivery reward.
        int scoopPhase = NeedsScoop || CombinedScoopDelivery ? WorksiteJob.ScoopHoldPhase : phase;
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
        float liftLoadFraction = CombinedScoopDelivery ? ScoopDeliveryLoadM3 / capacity : ScoopFillRatio;
        bool loaded = load + RatioEpsilon >= liftLoadFraction;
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
        // 4A-5: score the A soil that stayed aloft throughout the last two seconds.
        bool clear = Map.Tip.position.y >= Map.SurfaceY(Map.Tip.position) + .08f && !Rig.BucketGrounded;
        retention ??= CombinedScoopDelivery ? new ScoopRetentionWindow(ScoopDeliveryLoadM3) : new ScoopRetentionWindow();
        reward += retention.Advance(dt, metrics.payload_a_m3, Map.Tip.position.y, clear, out bool success);
        if (!success) return reward;
        if (NeedsScoop || CombinedScoopDelivery)
        {
            if (!actionBoundary) return reward;
            BeginDump(metrics.payload_a_m3, metrics.deposited_a_m3);
            return CombinedScoopDelivery ? reward : 0f;
        }
        Complete("loaded_and_lifted");
        return reward;
    }
}
