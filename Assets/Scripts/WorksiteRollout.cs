using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading;
using UnityEngine;

[Serializable]
public sealed class WorksiteJob
{
    public const int Inputs = ExcavationWorksite.ObservationCount, MoveIndex = 2;
    public const int ScoopDeliverPhase = 6;
    internal const int ScoopHoldPhase = 5;
    public const int PrimitiveActions = StraightDriveTraining.ActionCount * BucketPivotArea.ActionCount;
    public const float PrimitiveDecisionSeconds = .2f;
    public static readonly string[] Stages = { "drive", "pivot", "move", "scoop", "dump" };
    static readonly string[] StepPrefixes = { "1", "2", "3", "4A", "4B" };
    static readonly string[][] Phases = {
        new[] { "approach", "park" }, new[] { "rear_contact", "turn", "land" }, new[] { "park" },
        new[] { "align", "cut", "load", "lift", "hold" }, new[] { "deposit", "deliver" }
    };
    static readonly string[] FeePivotPhases = { "heading_align" };
    static readonly string[] FeeDumpPhases = { "deposit" };
    static readonly string[] FeeScoopPhases = Phases[3].Append("scoop_and_deposit").ToArray();
    public string stage, policy, drive, pivot, move, scoop, dump;
    // Empty preserves the original PPO task. APPO jobs select native, near, medium, or a signed angle.
    public string pivotGoal;
    public bool simpleTurnTest;
    public bool fee;
    public bool useCurrentFeeSettings;
    public int materialEpisode;
    public WorksiteFeeSoil.ManualMaterial previewMaterial;
    public int episode, seed, version, phase;
    public float seconds, timeScale = 100f;
    public bool evaluate;
    public int ObservationCount => fee ? WorksiteFeeSoil.Inputs : Inputs;
    public int ActionCount => fee && stage != "move" ? WorksiteFeeSoil.PrimitiveActions : Actions(stage);

    internal static bool SupportsFeeTraining(string stage, int phase) =>
        (stage, phase) is ("scoop", ScoopHoldPhase or ScoopDeliverPhase) or ("dump", 1);

    public static int StageIndex(string name)
    {
        int index = Array.IndexOf(Stages, name);
        if (index < 0) throw new ArgumentException($"Unknown worksite stage '{name}'. Expected {string.Join(", ", Stages)}.");
        return index;
    }

    public static int Actions(string name) => StageIndex(name) == MoveIndex ? 2 : PrimitiveActions;

    // IDs 0–8 brake, 9–17 advance, 18–26 reverse. The remainder selects the same joint on every skill.
    public static void DecodePrimitive(int action, out int track, out int joint)
    {
        if ((uint)action >= PrimitiveActions) throw new ArgumentOutOfRangeException(nameof(action));
        track = action / BucketPivotArea.ActionCount;
        joint = action % BucketPivotArea.ActionCount;
    }

    public static string[] PhaseNames(string stage, bool fee = false) => (fee, stage) switch {
        (true, "pivot") => FeePivotPhases,
        (true, "dump") => FeeDumpPhases,
        (true, "scoop") => FeeScoopPhases,
        _ => Phases[StageIndex(stage)]
    };

    public static void ValidatePivotGoal(string stage, int phase, string goal, bool fee = false)
    {
        if (string.IsNullOrEmpty(goal)) return;
        if (stage != "pivot" || (fee ? phase != 1 : phase != 2 && phase != 3))
            throw new ArgumentException("A pivot goal requires FEE heading alignment or legacy pivot phase 2 or 3.");
        if (goal == "native" || goal == "near" || goal == "medium") return;
        if (!float.TryParse(goal, NumberStyles.Float, CultureInfo.InvariantCulture, out var degrees) ||
            !float.IsFinite(degrees) || Mathf.Abs(degrees) > 180f)
            throw new ArgumentException($"Invalid pivotGoal '{goal}'. Use native, near, medium, or an angle from -180 to 180.");
    }

    public static string StepId(string stage, int phase, bool fee = false)
    {
        int index = StageIndex(stage);
        if (phase < 1 || phase > PhaseNames(stage, fee).Length) throw new ArgumentOutOfRangeException(nameof(phase));
        return $"{StepPrefixes[index]}-{phase}";
    }
}

[Serializable]
public sealed class WorksiteRolloutMetrics
{
    public float unit_weight_kn_m3, density_kg_m3, cohesion_pa, phi_deg, delta_rad;
    public float initial_distance_m, initial_bearing_deg;
    public float heading_hold_s;
    public float distance_m, bearing_error_deg, payload_a_m3, deposited_a_m3, cut_m3, peak_lift_m, start_dump_load_m3, elapsed_s;
    public bool pivot_rear_contact;
    public int pivot_edge_contacts;
    public float pivot_rear_contact_reward, pivot_edge_penalty, pivot_side_tilt_penalty, pivot_supported_turn_deg;
    public float scoop_aim_progress_reward, scoop_aim_worsening_penalty;
    public float dump_approach_reward, peak_dump_entry_load_m3;
    public float scoop_anchored_aim_deg, scoop_live_aim_deg, scoop_cut_radius_m;
    public bool scoop_chassis_stopped;
    public float phase_score;
}

// Each trajectory identifies its behavior policy and unique job. The trainer accepts only
// results matching its outstanding assignment, then updates after the whole batch arrives.
public sealed class WorksiteRollout
{
    const int Format = 0x33525357, FeeFormat = 0x46525357;
    public List<DigOnlyPpoPolicy.Step> steps;
    public bool success;
    public string end;
    public float totalReward;
    public WorksiteRolloutMetrics metrics;

    public static void Write(string path, WorksiteJob job, List<DigOnlyPpoPolicy.Step> steps,
                             bool success, string end, string metricsJson, float totalReward)
    {
        using (var w = new BinaryWriter(File.Create(path + ".tmp")))
        {
            w.Write(job.fee ? FeeFormat : Format);
            w.Write(job.stage);
            w.Write(job.version);
            w.Write(job.phase);
            w.Write(job.episode);
            w.Write(job.seed);
            w.Write(job.evaluate);
            w.Write(success);
            w.Write(end);
            w.Write(totalReward);
            w.Write(metricsJson);
            w.Write(job.evaluate ? 0 : steps.Count);
            if (!job.evaluate)
                foreach (var step in steps)
                {
                    if (step.Observation.Length != job.ObservationCount)
                        throw new InvalidDataException($"A {job.stage} rollout must contain {job.ObservationCount} inputs.");
                    w.Write(step.Action);
                    w.Write(step.LogProbability);
                    w.Write(step.Value);
                    w.Write(step.Reward);
                    w.Write(step.DurationSeconds);
                    foreach (float input in step.Observation) w.Write(input);
                }
        }
        RetrySharing(() => File.Move(path + ".tmp", path));
    }

    internal static string ReadSharedText(string path)
    {
        using var reader = new StreamReader(new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete));
        return reader.ReadToEnd();
    }

    internal static bool IsSharingViolation(IOException error) => (error.HResult & 0xffff) is 32 or 33 or 1175;

    internal static void RetrySharing(Action operation)
    {
        for (int attempt = 0; ; attempt++)
            try { operation(); return; }
            catch (IOException e) when (attempt < 20 && IsSharingViolation(e))
            { Thread.Sleep(25); }
    }

    static float Number(BinaryReader r)
    {
        float value = r.ReadSingle();
        if (!float.IsFinite(value)) throw new InvalidDataException("Non-finite worksite rollout value.");
        return value;
    }

    public static WorksiteRollout Read(string path, WorksiteJob job)
    {
        using var r = new BinaryReader(File.Open(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete));
        if (r.ReadInt32() != (job.fee ? FeeFormat : Format) || r.ReadString() != job.stage || r.ReadInt32() != job.version || r.ReadInt32() != job.phase ||
            r.ReadInt32() != job.episode || r.ReadInt32() != job.seed || r.ReadBoolean() != job.evaluate)
            throw new InvalidDataException($"Wrong stage, episode or policy version for {path}.");
        var result = new WorksiteRollout {
            success = r.ReadBoolean(), end = r.ReadString(), totalReward = Number(r),
            metrics = JsonUtility.FromJson<WorksiteRolloutMetrics>(r.ReadString())
        };
        int count = r.ReadInt32();
        long bytes = (long)count * (job.ObservationCount + 5) * sizeof(float);
        if (count < 0 || bytes != r.BaseStream.Length - r.BaseStream.Position || string.IsNullOrEmpty(result.end) ||
            result.metrics == null || !float.IsFinite(result.metrics.phase_score) ||
            result.metrics.phase_score < 0 || result.metrics.phase_score > 1 || (!job.evaluate && count == 0 &&
                (job.stage != "dump" || result.success || (result.end != "setup_timeout" && result.end != "setup_unstable"))))
            throw new InvalidDataException($"Incomplete or invalid trajectory for {path}.");
        result.steps = new List<DigOnlyPpoPolicy.Step>(count);
        for (int i = 0; i < count; i++)
        {
            var step = new DigOnlyPpoPolicy.Step {
                Action = r.ReadInt32(), LogProbability = Number(r), Value = Number(r), Reward = Number(r),
                DurationSeconds = Number(r), Observation = new float[job.ObservationCount]
            };
            if (step.Action < 0 || step.Action >= job.ActionCount || step.DurationSeconds <= 0)
                throw new InvalidDataException($"Invalid action or decision duration at step {i}.");
            for (int j = 0; j < step.Observation.Length; j++) step.Observation[j] = Number(r);
            result.steps.Add(step);
        }
        return result;
    }
}
