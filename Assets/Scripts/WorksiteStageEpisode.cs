using System;
using UnityEngine;

// One physical episode in ExcavationWorksite. The learner chooses actions; no gradients run here.
public sealed partial class WorksiteStageEpisode
{
    public const float ParkDistance = .4f, HoldSeconds = .5f, AngularTolerance = 5f;
    const float StopSpeed = .10f, StopAngularSpeed = 3f;
    const float RatioEpsilon = .000001f; // 0.060 / 0.075 m³ can round just below 80% in float.
    readonly ExcavationWorksite site;
    readonly string stage;
    readonly string pivotGoal;
    readonly bool simpleTurnTest;
    readonly bool feeHeadingAlignment;
    readonly int phase;
    readonly float duration;
    readonly WorksiteRolloutMetrics metrics = new();
    DigFillTrainingMap Map => site.Map;
    BucketPivotArea Rig => site.Rig;
    float settleTime, elapsed, held, initialCut;
    Vector3 startPosition;
    public bool Settling { get; private set; } = true;
    public bool NeedsScoop { get; private set; }
    public bool Success { get; private set; }
    internal bool CombinedScoopDelivery => site.FeeEnabled && stage == "scoop" && phase == WorksiteJob.ScoopDeliverPhase;
    internal bool DeliveringScoopLoad => CombinedScoopDelivery && sourceAtDumpStart > 0f;
    public bool Done => End != null;
    public string End { get; private set; }
    public string MetricsJson => JsonUtility.ToJson(metrics);
    public float PhaseScore => metrics.phase_score;
    public float? HeadingHoldSeconds => feeHeadingAlignment ? metrics.heading_hold_s : (float?)null;
    public string PhaseName { get; }
    public string CombinedSkill { get; private set; } = "move";

    public WorksiteStageEpisode(ExcavationWorksite site, string stage, int seed, float seconds, int phase = 0,
                                string pivotGoal = null, bool simpleTurnTest = false,
                                WorksiteFeeSoil.ManualMaterial previewMaterial = default)
    {
        this.site = site ? site : throw new ArgumentNullException(nameof(site));
        if (!(seconds > 0) || !float.IsFinite(seconds)) throw new ArgumentOutOfRangeException(nameof(seconds));
        if (stage == "final")
        {
            this.phase = 1;
            PhaseName = "move_and_earthwork";
        }
        else if (stage != "combined")
        {
            var names = WorksiteJob.PhaseNames(stage, site.FeeEnabled);
            // Older/manual preview settings omit phase and demonstrate the complete skill.
            this.phase = phase == 0 ? (stage == "scoop" ? WorksiteJob.ScoopHoldPhase : names.Length) : phase;
            if (this.phase < 1 || this.phase > names.Length) throw new ArgumentOutOfRangeException(nameof(phase));
            PhaseName = names[this.phase - 1];
        }
        else PhaseName = "preview";
        this.stage = stage;
        feeHeadingAlignment = site.FeeEnabled && stage == "pivot";
        WorksiteJob.ValidatePivotGoal(stage, this.phase, pivotGoal, site.FeeEnabled);
        this.pivotGoal = pivotGoal;
        if (simpleTurnTest && (stage != "pivot" || this.phase != 2))
            throw new ArgumentException("The simple turn test applies only to pivot phase 2.", nameof(simpleTurnTest));
        this.simpleTurnTest = simpleTurnTest;
        duration = seconds;
        NeedsScoop = stage == "dump" || stage == "final";
        site.BeginStage(seed, stage, this.phase, manualMaterial: previewMaterial);
        if (site.Fee is WorksiteFeeSoil soil)
        {
            metrics.unit_weight_kn_m3 = soil.UnitWeightKnM3;
            metrics.density_kg_m3 = soil.DensityKgM3;
            metrics.cohesion_pa = soil.CohesionPa;
            metrics.phi_deg = soil.FrictionDeg;
            metrics.delta_rad = (float)soil.InterfaceFrictionRad;
        }
    }

    // Stage 5 hands the same soil, vehicle and 158 observations to the next frozen skill.
    // The caller can move the travel marker independently. Switching never teleports or resets the machine.
    public void SetCombinedSkill(string skill)
    {
        if (stage != "combined" || (skill != "move" && skill != "scoop" && skill != "dump"))
            throw new InvalidOperationException("Combined skill must be move, scoop or dump.");
        if (skill == "scoop") TargetZone(Map.DigZone);
        if (skill == "dump") TargetZone(Map.FillZone);
        CombinedSkill = skill;
    }

    void TargetZone(Bounds zone)
    {
        var center = zone.center;
        center.y = Map.SurfaceY(center);
        site.SetTravelTarget(center);
    }

    // Start the pivot expert's angular reference at the handoff, keeping the entire physical state.
    public void BeginPivotOption() => site.ResetPivotReference();

    public void Observe(float[] destination) => site.Observe(destination, site.AppliedDrive, Mathf.Clamp01(1f - elapsed / duration));

    internal void ObservePivotHeading(float[] destination) => site.WritePivotHeadingObservation(destination);

    public void Apply(int driveAction, int jointAction, bool pivotOption = false)
        => site.SetCommand(driveAction, jointAction, pivotOption);

    // Costs and gains are measured after the physics step. Warm-up and settle steps produce no training reward.
    public float Tick(float dt, bool actionBoundary = true)
    {
        if (Done) return 0f;
        if (!(dt > 0f) || !float.IsFinite(dt)) throw new ArgumentOutOfRangeException(nameof(dt));
        if (Settling)
        {
            settleTime += dt;
            if (settleTime + .0001f < .6f) return 0f;
            Settling = false;
            startPosition = Rig.Chassis.position;
            if (stage == "drive" && phase == 2)
            {
                Map.AlignDriveParkGoal();
                TargetZone(Map.DigZone);
            }
            else SetEpisodeGoal();
            startDistance = prevDistance = BoxDistance(startPosition, Map.DigZone);
            prevTipDistance = BoxDistance(Map.Tip.position, Map.DigZone);
            initialBearing = BearingError(out bool hasInitialBearing);
            if (feeHeadingAlignment && hasInitialBearing) previousFeeHeadingError = Mathf.Abs(initialBearing);
            metrics.initial_distance_m = startDistance; // Horizontal distance to the A footprint.
            metrics.initial_bearing_deg = initialBearing; // Signed bearing to its center at the settled pose.
            lastHeading = Rig.Heading;
            restingFrontHeight = Rig.FrontTrackHeight;
            if (stage == "scoop" && phase == 1)
            {
                alignmentTargetAtStart = HorizontalFromSwingPivot(Map.DigZone.center);
                MeasureScoopAlignment();
                initialAim = bestAim = previousAim = metrics.scoop_anchored_aim_deg;
            }
            else initialAim = bestAim = previousAim = BucketAim();
            minimumLoadedTipY = float.PositiveInfinity;
            initialCut = (float)Map.Soil.TerrainCutVolume;
            if (stage == "final") BeginFinal();
            return 0f;
        }

        elapsed += dt;
        metrics.elapsed_s = elapsed;
        metrics.distance_m = BoxDistance(Rig.Chassis.position, Map.DigZone);
        float signedBearing = BearingError(out bool hasBearing);
        metrics.bearing_error_deg = Mathf.Abs(signedBearing);
        if (stage == "scoop" && phase == 1) MeasureScoopAlignment();
        bool wasSetup = NeedsScoop;
        float pivotPenalty = 0f;
        if (simpleTurnTest)
        {
            bool teeth = Rig.BucketTeethGrounded;
            RecordPivotEdgeContact(teeth, dt);
            pivotPenalty = teeth ? SimpleTurnTeethPenaltyPerSecond * dt : 0f;
            metrics.pivot_edge_penalty += pivotPenalty;
        }
        else if (stage == "pivot" && !feeHeadingAlignment)
        {
            pivotPenalty = PivotSideTiltPenalty(Rig.SideTiltDegrees, dt);
            metrics.pivot_side_tilt_penalty += pivotPenalty;
        }
        var pos = Rig.Chassis.position - Map.transform.position;
        if (!float.IsFinite(pos.sqrMagnitude) || Mathf.Abs(pos.x) > Map.PlayableHalfWidth || Mathf.Abs(pos.z) > Map.PlayableHalfWidth ||
            pos.y < -1f || Rig.Chassis.transform.up.y < .60f)
        {
            End = wasSetup ? "setup_unstable" : "unstable";
            metrics.phase_score = 0f;
            metrics.heading_hold_s = 0f;
            Apply(StraightDriveTraining.Brake, BucketPivotArea.Hold);
            return -pivotPenalty - (stage == "final" ? 1f : 0f);
        }
        float reward;
        switch (stage)
        {
            case "drive": reward = DriveReward(dt); break;
            case "move": reward = MoveReward(dt); break;
            case "pivot":
                if (feeHeadingAlignment) reward = FeeHeadingReward(dt, signedBearing, hasBearing);
                else reward = (simpleTurnTest ? SimpleTurnReward(dt) : PivotReward(dt)) - pivotPenalty;
                break;
            default:
                float payload = Map.Soil.TrainingPayloadM3(out double sourceM3);
                metrics.payload_a_m3 = (float)sourceM3;
                metrics.cut_m3 = (float)Map.Soil.TerrainCutVolume - initialCut;
                metrics.deposited_a_m3 = (float)Map.Soil.TrainingRetainedCutSourceM3;
                if (stage == "combined") reward = 0f;
                else if (stage == "final") reward = FinalReward(dt, payload, actionBoundary);
                else if (DeliveringScoopLoad) reward = DumpReward();
                else if (stage == "scoop" || NeedsScoop) reward = ScoopReward(dt, payload, actionBoundary);
                else reward = DumpReward();
                break;
        }
        if (!Done && elapsed + .0001f >= duration) End = NeedsScoop ? "setup_timeout" : "timeout";
        if (Done) Apply(StraightDriveTraining.Brake, BucketPivotArea.Hold);
        return wasSetup && stage != "final" ? 0f : reward;
    }

    // 1-2와 3-1은 동일한 실제 정차 판정을 쓴다.
    bool ParkedForHold(float dt)
    {
        bool parked = metrics.distance_m <= ParkDistance && ChassisStopped() && Rig.GroundedCount >= 4;
        held = parked ? held + dt : 0f;
        return held + .0001f >= HoldSeconds;
    }

    bool ChassisStopped() => site.AppliedDrive == StraightDriveTraining.Brake &&
        Vector3.ProjectOnPlane(Rig.Chassis.linearVelocity, Vector3.up).magnitude <= StopSpeed &&
        Mathf.Abs(Rig.Chassis.angularVelocity.y * Mathf.Rad2Deg) <= StopAngularSpeed;

    void Complete(string reason) { metrics.phase_score = 1f; Success = true; End = reason; }

    float BearingError(out bool hasDirection)
    {
        if (feeHeadingAlignment) return site.LivePivotBearingErrorDegrees(out hasDirection);
        hasDirection = true;
        // Bucket-assisted pivot episodes measure progress against the initial heading reference.
        if (stage == "pivot") return Mathf.DeltaAngle(Rig.Heading, site.PivotGoalYaw);
        var delta = site.TravelTarget - Rig.Chassis.position;
        return Mathf.DeltaAngle(Rig.Heading, Mathf.Atan2(delta.x, delta.z) * Mathf.Rad2Deg);
    }

    Vector3 HorizontalFromSwingPivot(Vector3 point) =>
        Vector3.ProjectOnPlane(point - Map.Joints[3].transform.position, Vector3.up);

    float BucketAim() =>
        Vector3.Angle(HorizontalFromSwingPivot(Map.Tip.position), HorizontalFromSwingPivot(Map.DigZone.center));

    static float BoxDistance(Vector3 point, Bounds box)
    {
        point.y = box.center.y;
        return Vector3.Distance(point, box.ClosestPoint(point));
    }
}
