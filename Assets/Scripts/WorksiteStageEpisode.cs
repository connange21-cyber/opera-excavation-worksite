using System;
using UnityEngine;

// One physical episode in ExcavationWorksite. The learner chooses actions; no gradients run here.
public sealed class WorksiteStageEpisode
{
    public const float ParkDistance = .4f, HoldSeconds = .5f, AngularTolerance = 5f;
    public const float ScoopFillRatio = .8f, LiftHeight = .15f, DumpFraction = .70f;
    const float LiftRewardHeight = .30f;
    const float RatioEpsilon = .000001f; // 0.060 / 0.075 m³ can round just below 80% in float.
    readonly ExcavationWorksite site;
    readonly string stage;
    readonly int phase;
    readonly float duration;
    readonly WorksiteRolloutMetrics metrics = new();
    DigFillTrainingMap Map => site.Map;
    BucketPivotArea Rig => site.Rig;
    float settleTime, elapsed, held, startDistance, prevDistance, prevTipDistance;
    float initialBearing, lastHeading, supportedTurn, restingClearance, lastTurnScore;
    float lastCut, lastLoad, lastLift, bestAim, minimumLoadedTipY, sourceAtDumpStart, retainedAtStart;
    float initialCut, initialAim, priorDelivery;
    Vector3 startPosition;
    bool supportedPreviously, alignmentFinished;
    int drive;
    public bool Settling { get; private set; } = true;
    public bool NeedsScoop { get; private set; }
    public bool Success { get; private set; }
    public bool Done => End != null;
    public string End { get; private set; }
    public string MetricsJson => JsonUtility.ToJson(metrics);
    public float PhaseScore => metrics.phase_score;
    public string PhaseName { get; }
    public string CombinedSkill { get; private set; } = "move";

    public WorksiteStageEpisode(ExcavationWorksite site, string stage, int seed, float seconds, int phase = 0)
    {
        this.site = site ? site : throw new ArgumentNullException(nameof(site));
        if (!(seconds > 0) || !float.IsFinite(seconds)) throw new ArgumentOutOfRangeException(nameof(seconds));
        bool navigation = stage == "drive" || stage == "pivot" || stage == "move";
        if (stage != "combined")
        {
            var names = WorksiteJob.PhaseNames(stage);
            // Older/manual preview settings omit phase and demonstrate the complete skill.
            this.phase = phase == 0 ? names.Length : phase;
            if (this.phase < 1 || this.phase > names.Length) throw new ArgumentOutOfRangeException(nameof(phase));
            PhaseName = names[this.phase - 1];
        }
        else PhaseName = "preview";
        this.stage = stage;
        duration = seconds;
        NeedsScoop = stage == "dump";
        site.BeginStage(seed, navigation, stage == "drive");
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
            lastHeading = Rig.Heading;
            restingClearance = Rig.FrontClearance;
            initialAim = bestAim = BucketAim();
            minimumLoadedTipY = float.PositiveInfinity;
            initialCut = (float)Map.Soil.TerrainCutVolume;
            return 0f;
        }

        elapsed += dt;
        metrics.elapsed_s = elapsed;
        metrics.distance_m = BoxDistance(Rig.Chassis.position, Map.DigZone);
        metrics.bearing_error_deg = Mathf.Abs(BearingError());
        bool wasSetup = NeedsScoop;
        var pos = Rig.Chassis.position - Map.transform.position;
        if (!float.IsFinite(pos.sqrMagnitude) || Mathf.Abs(pos.x) > 14f || Mathf.Abs(pos.z) > 14f ||
            pos.y < -1f || Rig.Chassis.transform.up.y < .60f)
        {
            End = wasSetup ? "setup_unstable" : "unstable";
            metrics.phase_score = 0f;
            Apply(StraightDriveTraining.Brake, BucketPivotArea.Hold);
            return 0f;
        }
        float reward;
        switch (stage)
        {
            case "drive": reward = TravelReward(dt, true); break;
            case "move": reward = TravelReward(dt, false); break;
            case "pivot": reward = PivotReward(dt); break;
            default:
                float payload = Map.Soil.TrainingPayloadM3(out double sourceM3);
                metrics.payload_a_m3 = (float)sourceM3;
                metrics.cut_m3 = (float)Map.Soil.TerrainCutVolume - initialCut;
                metrics.deposited_a_m3 = (float)Map.Soil.TrainingRetainedCutSourceM3;
                if (stage == "combined") reward = 0f;
                else if (stage == "scoop" || NeedsScoop) reward = ScoopReward(dt, payload);
                else reward = DumpReward();
                break;
        }
        if (!Done && elapsed + .0001f >= duration) End = NeedsScoop ? "setup_timeout" : "timeout";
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
        if (straight && phase == 1)
        {
            metrics.phase_score = Mathf.Clamp01((startDistance - distance) / Mathf.Max(.001f, startDistance - ParkDistance));
            if (distance <= ParkDistance) Complete("approached");
        }
        else if (held + .0001f >= HoldSeconds) { Complete("parked"); reward += 1f; }
        return reward;
    }

    float PivotReward(float dt)
    {
        float error = metrics.bearing_error_deg;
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
        // Credited yaw must both reduce the bearing error and come from a bucket-supported turn.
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
        bool settled = Rig.GroundedCount == 6 && !Rig.BucketGrounded &&
            Rig.Chassis.linearVelocity.magnitude <= .15f && Mathf.Abs(Rig.Chassis.angularVelocity.y * Mathf.Rad2Deg) <= 2f;
        bool aligned = error <= AngularTolerance && usedBucket && settled &&
            Vector3.ProjectOnPlane(Rig.Chassis.position - startPosition, Vector3.up).sqrMagnitude <= 1f;
        held = aligned ? held + dt : 0f;
        if (held + .0001f >= HoldSeconds) { Complete("aligned_landed"); reward += 1f; }
        return reward;
    }

    float ScoopReward(float dt, float totalPayload)
    {
        // A 4B worker always runs the entire learned scoop to prepare a real load.
        int scoopPhase = NeedsScoop ? WorksiteJob.PhaseNames("scoop").Length : phase;
        float aim = BucketAim();
        float capacity = site.BucketVolumeM3;
        float reward = 0f;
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
        // Net geometry, actual retained A-origin load, and real lift. Repeated scooping/dropping isn't cumulative credit.
        float cut = Mathf.Clamp01(metrics.cut_m3 / capacity);
        float load = Mathf.Clamp01(metrics.payload_a_m3 / capacity);
        reward += .25f * (cut - lastCut);
        lastCut = cut;
        if (scoopPhase == 2)
        {
            metrics.phase_score = cut;
            if (cut + RatioEpsilon >= 1f) Complete("cut_target");
            return reward;
        }
        reward += load - lastLoad;
        lastLoad = load;
        if (scoopPhase == 3)
        {
            metrics.phase_score = load;
            if (load + RatioEpsilon >= 1f) Complete("load_target");
            return reward;
        }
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
        bool clear = Map.Tip.position.y >= Map.SurfaceY(Map.Tip.position) + .08f && !Rig.BucketGrounded;
        held = loaded && lift >= .999f && clear ? held + dt : 0f;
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
        if (phase == 1) metrics.phase_score = Mathf.Clamp01(fraction / DumpFraction);
        if (fraction + RatioEpsilon >= DumpFraction)
        {
            Complete("source_retained_in_B");
            if (phase == 2) gain += 1f;
        }
        return gain;
    }

    void Complete(string reason) { metrics.phase_score = 1f; Success = true; End = reason; }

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
