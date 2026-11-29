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
    public bool Done => End != null;
    public string End { get; private set; }
    public string MetricsJson => JsonUtility.ToJson(metrics);
    public float PhaseScore => metrics.phase_score;
    public string PhaseName { get; }
    public string CombinedSkill { get; private set; } = "move";

    public WorksiteStageEpisode(ExcavationWorksite site, string stage, int seed, float seconds, int phase = 0,
                                string pivotGoal = null)
    {
        this.site = site ? site : throw new ArgumentNullException(nameof(site));
        if (!(seconds > 0) || !float.IsFinite(seconds)) throw new ArgumentOutOfRangeException(nameof(seconds));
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
        WorksiteJob.ValidatePivotGoal(stage, this.phase, pivotGoal);
        this.pivotGoal = pivotGoal;
        duration = seconds;
        NeedsScoop = stage == "dump";
        site.BeginStage(seed, stage, this.phase);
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
            SetEpisodeGoal();
            startDistance = prevDistance = BoxDistance(startPosition, Map.DigZone);
            prevTipDistance = BoxDistance(Map.Tip.position, Map.DigZone);
            initialBearing = BearingError();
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
            return 0f;
        }

        elapsed += dt;
        metrics.elapsed_s = elapsed;
        metrics.distance_m = BoxDistance(Rig.Chassis.position, Map.DigZone);
        metrics.bearing_error_deg = Mathf.Abs(BearingError());
        if (stage == "scoop" && phase == 1) MeasureScoopAlignment();
        bool wasSetup = NeedsScoop;
        float sideTiltPenalty = 0f;
        if (stage == "pivot")
        {
            sideTiltPenalty = PivotSideTiltPenalty(Rig.SideTiltDegrees, dt);
            metrics.pivot_side_tilt_penalty += sideTiltPenalty;
        }
        var pos = Rig.Chassis.position - Map.transform.position;
        if (!float.IsFinite(pos.sqrMagnitude) || Mathf.Abs(pos.x) > 14f || Mathf.Abs(pos.z) > 14f ||
            pos.y < -1f || Rig.Chassis.transform.up.y < .60f)
        {
            End = wasSetup ? "setup_unstable" : "unstable";
            metrics.phase_score = 0f;
            Apply(StraightDriveTraining.Brake, BucketPivotArea.Hold);
            return -sideTiltPenalty;
        }
        float reward;
        switch (stage)
        {
            case "drive": reward = DriveReward(dt); break;
            case "move": reward = MoveReward(dt); break;
            case "pivot": reward = PivotReward(dt) - sideTiltPenalty; break;
            default:
                float payload = Map.Soil.TrainingPayloadM3(out double sourceM3);
                metrics.payload_a_m3 = (float)sourceM3;
                metrics.cut_m3 = (float)Map.Soil.TerrainCutVolume - initialCut;
                metrics.deposited_a_m3 = (float)Map.Soil.TrainingRetainedCutSourceM3;
                if (stage == "combined") reward = 0f;
                else if (stage == "scoop" || NeedsScoop) reward = ScoopReward(dt, payload, actionBoundary);
                else reward = DumpReward();
                break;
        }
        if (!Done && elapsed + .0001f >= duration) End = NeedsScoop ? "setup_timeout" : "timeout";
        if (Done) Apply(StraightDriveTraining.Brake, BucketPivotArea.Hold);
        return wasSetup ? 0f : reward;
    }

    // 1-2와 3-1은 동일한 실제 정차 판정을 쓴다.
    bool ParkedForHold(float dt)
    {
        bool parked = metrics.distance_m <= ParkDistance && site.AppliedDrive == StraightDriveTraining.Brake &&
            Vector3.ProjectOnPlane(Rig.Chassis.linearVelocity, Vector3.up).magnitude <= StopSpeed &&
            Mathf.Abs(Rig.Chassis.angularVelocity.y * Mathf.Rad2Deg) <= StopAngularSpeed && Rig.GroundedCount >= 4;
        held = parked ? held + dt : 0f;
        return held + .0001f >= HoldSeconds;
    }

    void Complete(string reason) { metrics.phase_score = 1f; Success = true; End = reason; }

    float BearingError()
    {
        // In the pivot task, translating the chassis cannot earn heading progress.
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
