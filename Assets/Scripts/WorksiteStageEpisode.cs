using System;
using UnityEngine;

// One physical episode in ExcavationWorksite. The learner chooses actions; no gradients run here.
public sealed class WorksiteStageEpisode
{
    public const float ParkDistance = .4f, HoldSeconds = .5f, AngularTolerance = 5f;
    public const float ScoopFillRatio = .8f, LiftHeight = .15f, DumpFraction = .70f;
    const float LiftRewardHeight = .30f;
    readonly ExcavationWorksite site;
    readonly string stage;
    readonly float duration;
    readonly WorksiteRolloutMetrics metrics = new();
    DigFillTrainingMap Map => site.Map;
    BucketPivotArea Rig => site.Rig;
    float settleTime, elapsed, held, startDistance, prevDistance, prevTipDistance;
    float prevAngle, initialBearing, lastHeading, supportedTurn, restingClearance;
    float lastCut, lastLoad, lastLift, bestAim, minimumLoadedTipY, sourceAtDumpStart, retainedAtStart;
    float initialCut, priorDelivery;
    Vector3 startPosition;
    bool supportedPreviously, alignmentFinished;
    int drive;
    public bool Settling { get; private set; } = true;
    public bool NeedsScoop { get; private set; }
    public bool Success { get; private set; }
    public bool Done => End != null;
    public string End { get; private set; }
    public string MetricsJson => JsonUtility.ToJson(metrics);
    public string CombinedSkill { get; private set; } = "move";

    public WorksiteStageEpisode(ExcavationWorksite site, string stage, int seed, float seconds)
    {
        this.site = site ? site : throw new ArgumentNullException(nameof(site));
        if (!(seconds > 0) || !float.IsFinite(seconds)) throw new ArgumentOutOfRangeException(nameof(seconds));
        bool navigation = stage == "drive" || stage == "pivot" || stage == "move";
        bool fixedBase = stage == "scoop" || stage == "dump";
        if (!navigation && !fixedBase && stage != "combined") throw new ArgumentException("Unknown worksite stage: " + stage);
        this.stage = stage;
        duration = seconds;
        NeedsScoop = stage == "dump";
        site.BeginStage(seed, navigation, stage == "drive", fixedBase);
    }

    // Stage 5 hands the same soil, vehicle and 158 observations to the next frozen skill.
    // The caller can move the travel marker independently. Switching never teleports or resets the machine.
    public void SetCombinedSkill(string skill)
    {
        if (stage != "combined" || (skill != "move" && skill != "scoop" && skill != "dump"))
            throw new InvalidOperationException("Combined skill must be move, scoop or dump.");
        if (skill != CombinedSkill) Apply(StraightDriveTraining.Brake, BucketPivotArea.Hold);
        CombinedSkill = skill;
    }

    public void Observe(float[] destination) => site.Observe(destination, drive, Mathf.Clamp01(1f - elapsed / duration));

    public void Apply(int driveAction, int jointAction)
    {
        if (stage == "drive" && jointAction != BucketPivotArea.Hold ||
            (stage == "pivot" || stage == "scoop" || stage == "dump") && driveAction != StraightDriveTraining.Brake)
            throw new ArgumentException("Command is outside this stage's action space.");
        drive = driveAction;
        site.SetCommand(driveAction, jointAction);
    }

    // Costs and gains are measured after the physics step. Warm-up and settle steps produce no training reward.
    public float Tick(float dt)
    {
        if (Done) return 0f;
        if (!(dt > 0f) || !float.IsFinite(dt)) throw new ArgumentOutOfRangeException(nameof(dt));
        if (Settling)
        {
            settleTime += dt;
            if (settleTime + .0001f < .6f) return 0f;
            Settling = false;
            startPosition = Rig.Chassis.position;
            site.SetTravelTarget(site.TravelTarget);
            startDistance = prevDistance = BoxDistance(startPosition, Map.DigZone);
            prevTipDistance = BoxDistance(Map.Tip.position, Map.DigZone);
            initialBearing = BearingError();
            prevAngle = Mathf.Abs(initialBearing);
            lastHeading = Rig.Heading;
            restingClearance = Rig.FrontClearance;
            bestAim = BucketAim();
            minimumLoadedTipY = float.PositiveInfinity;
            initialCut = (float)Map.Soil.TerrainCutVolume;
            return 0f;
        }

        elapsed += dt;
        metrics.elapsed_s = elapsed;
        metrics.distance_m = BoxDistance(Rig.Chassis.position, Map.DigZone);
        metrics.bearing_error_deg = Mathf.Abs(BearingError());
        bool wasSetup = NeedsScoop;
        float reward;
        switch (stage)
        {
            case "drive": reward = TravelReward(dt, true); break;
            case "move": reward = TravelReward(dt, false); break;
            case "pivot": reward = PivotReward(dt); break;
            default:
                Map.Soil.TrainingPayloadM3(out double sourceM3);
                metrics.payload_a_m3 = (float)sourceM3;
                metrics.cut_m3 = (float)Map.Soil.TerrainCutVolume - initialCut;
                metrics.deposited_a_m3 = (float)Map.Soil.TrainingRetainedCutSourceM3;
                reward = stage == "combined" ? 0f : stage == "scoop" || NeedsScoop ? ScoopReward(dt) : DumpReward();
                break;
        }
        if (!Done)
        {
            var pos = Rig.Chassis.position - Map.transform.position;
            if (!float.IsFinite(pos.sqrMagnitude) || Mathf.Abs(pos.x) > 14f || Mathf.Abs(pos.z) > 14f ||
                pos.y < -1f || Rig.Chassis.transform.up.y < .60f)
                End = wasSetup ? "setup_unstable" : "unstable";
            else if (elapsed + .0001f >= duration) End = NeedsScoop ? "setup_timeout" : "timeout";
        }
        if (Done) Apply(StraightDriveTraining.Brake, BucketPivotArea.Hold);
        return wasSetup ? 0f : reward;
    }

    float TravelReward(float dt, bool straight)
    {
        float distance = metrics.distance_m;
        bool parked = distance <= ParkDistance && drive == StraightDriveTraining.Brake &&
            Vector3.ProjectOnPlane(Rig.Chassis.linearVelocity, Vector3.up).magnitude <= .10f &&
            Mathf.Abs(Rig.Chassis.angularVelocity.y * Mathf.Rad2Deg) <= 3f && Rig.GroundedCount >= 4;
        held = parked ? held + dt : 0f;
        float reward = 0f;
        if (straight)
        {
            // Signed progress cancels on a retreat. The chassis measure also works with A behind the machine.
            float tipDistance = BoxDistance(Map.Tip.position, Map.DigZone);
            reward = (prevDistance - distance + .25f * (prevTipDistance - tipDistance)) / Mathf.Max(1f, startDistance);
            prevTipDistance = tipDistance;
            prevDistance = distance;
        }
        if (held + .0001f >= HoldSeconds) { Complete("parked"); reward += 1f; }
        return reward;
    }

    float PivotReward(float dt)
    {
        float error = metrics.bearing_error_deg;
        bool supported = Rig.FrontRaised && Rig.BucketGrounded;
        float reward = (prevAngle - error) / 180f;
        prevAngle = error;
        if (supported)
        {
            float peak = Mathf.Max(metrics.peak_lift_m, Rig.FrontClearance - restingClearance);
            reward += .25f * (Mathf.Clamp01(peak / LiftRewardHeight) - Mathf.Clamp01(metrics.peak_lift_m / LiftRewardHeight));
            metrics.peak_lift_m = peak;
            if (supportedPreviously) supportedTurn += Mathf.DeltaAngle(lastHeading, Rig.Heading);
        }
        supportedPreviously = supported;
        lastHeading = Rig.Heading;
        bool usedBucket = Mathf.Abs(initialBearing) <= AngularTolerance ||
            Mathf.Sign(initialBearing) * supportedTurn >= .5f * Mathf.Abs(initialBearing);
        bool settled = Rig.GroundedCount == 6 && !Rig.BucketGrounded &&
            Rig.Chassis.linearVelocity.magnitude <= .15f && Mathf.Abs(Rig.Chassis.angularVelocity.y * Mathf.Rad2Deg) <= 2f;
        bool aligned = error <= AngularTolerance && usedBucket && settled &&
            Vector3.ProjectOnPlane(Rig.Chassis.position - startPosition, Vector3.up).sqrMagnitude <= 1f;
        held = aligned ? held + dt : 0f;
        if (held + .0001f >= HoldSeconds) { Complete("aligned_landed"); reward += 1f; }
        return reward;
    }

    float ScoopReward(float dt)
    {
        float aim = BucketAim();
        float capacity = site.BucketVolumeM3;
        float reward = 0f;
        if (!alignmentFinished)
        {
            float nextBest = Mathf.Min(bestAim, aim);
            reward += .15f * (bestAim - nextBest) / 180f;
            bestAim = nextBest;
            alignmentFinished = aim <= AngularTolerance || metrics.payload_a_m3 > .001f;
        }
        // Net geometry, actual retained A-origin load, and real lift. Repeated scooping/dropping isn't cumulative credit.
        float cut = Mathf.Clamp01(metrics.cut_m3 / capacity);
        float load = Mathf.Clamp01(metrics.payload_a_m3 / capacity);
        if (load > .01f) minimumLoadedTipY = Mathf.Min(minimumLoadedTipY, Map.Tip.position.y);
        else minimumLoadedTipY = float.PositiveInfinity;
        float lift = load > .01f ? Mathf.Clamp01((Map.Tip.position.y - minimumLoadedTipY) / LiftHeight) : 0f;
        float loadedLift = load * lift;
        reward += .25f * (cut - lastCut) + (load - lastLoad) + .35f * (loadedLift - lastLift);
        lastCut = cut; lastLoad = load; lastLift = loadedLift;
        bool clear = Map.Tip.position.y >= Map.SurfaceY(Map.Tip.position) + .08f && !Rig.BucketGrounded;
        held = load >= ScoopFillRatio && lift >= .999f && clear ? held + dt : 0f;
        if (held + .0001f < HoldSeconds) return reward;
        if (NeedsScoop)
        {
            // Start 4B at the actual loaded 4A pose. Provenance and terrain continue uninterrupted.
            NeedsScoop = false;
            elapsed = held = 0f;
            sourceAtDumpStart = metrics.start_dump_load_m3 = metrics.payload_a_m3;
            retainedAtStart = metrics.deposited_a_m3;
            priorDelivery = 0f;
            return 0f;
        }
        Complete("loaded_and_lifted");
        return reward + 1f;
    }

    float DumpReward()
    {
        float fraction = Mathf.Clamp01((metrics.deposited_a_m3 - retainedAtStart) / sourceAtDumpStart);
        float gain = fraction - priorDelivery;
        priorDelivery = fraction;
        if (fraction >= DumpFraction)
        {
            Complete("source_retained_in_B");
            gain += 1f;
        }
        return gain;
    }

    void Complete(string reason) { Success = true; End = reason; }

    float BearingError()
    {
        var delta = site.TravelTarget - Rig.Chassis.position;
        return Mathf.DeltaAngle(Rig.Heading, Mathf.Atan2(delta.x, delta.z) * Mathf.Rad2Deg);
    }

    float BucketAim()
    {
        var pivot = Map.Joints[3].transform.position;
        var tip = Vector3.ProjectOnPlane(Map.Tip.position - pivot, Vector3.up);
        var target = Vector3.ProjectOnPlane(Map.DigZone.center - pivot, Vector3.up);
        return Vector3.Angle(tip, target);
    }

    static float BoxDistance(Vector3 point, Bounds box)
    {
        point.y = box.center.y;
        return Vector3.Distance(point, box.ClosestPoint(point));
    }
}
