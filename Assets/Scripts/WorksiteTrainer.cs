using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;
using Debug = UnityEngine.Debug;

// The central player runs before scene loading. Only the worker players advance Unity physics.
public static class WorksiteTrainer
{
    const string PolicyName = "policy.bin";
    const int Milestone = 1000;
    const int EvaluationEpisodes = 100, PassPercent = 95;
    static string EvaluationRuleFor(string stage) => stage == "pivot"
        ? "worksite-mean95-and-success95-of100-pivot-rear-v2"
        : "worksite-mean95-and-success95-of100-v1";
    internal const string ScoopAlignmentRule = "fixed-bearing-reachable-stationary-v1";
    const string ScoopHoldRule = "retained-a-volume-2s-v1";
    const string GateMetric = "mean_phase_score_and_success_rate";

    [Serializable]
    sealed class Settings
    {
        public string project, stage = "drive", resumeFrom, drive, pivot, move, scoop, dump;
        public int episodes = 10000, workers = 4, batchSize = 16, seed = 42, evalEvery = 200, evalEpisodes = EvaluationEpisodes;
        public float seconds = 60, timeScale = 100;
        public bool autoAdvance;
        public bool fee;
        public string feeSettings;
        public int additionalEpisodes, saveEvery = Milestone;
        public int phase; // 0 follows the curriculum; a positive index trains only the selected component.
    }

    [Serializable]
    sealed class RunInfo
    {
        public string stage, parentCheckpoint, requestedCheckpoint, drive, pivot, move, scoop, dump;
        public int startingEpisode, observationCount = WorksiteJob.Inputs;
        public int worksiteVersion = 3, actionCount;
        public float primitiveDecisionSeconds = WorksiteJob.PrimitiveDecisionSeconds;
        public int phase;
        public string phaseName, stepId;
        public string evaluationRule; // Absent in checkpoints certified under the older 80% rule.
        public string scoopAlignmentRule, scoopHoldRule;
        // One cumulative policy episode per mastered reward component (zero = not yet mastered).
        public int[] phasePassedAt;
        public Settings settings;
        public bool TracksFeeDelivery => settings.fee &&
            (stage == "dump" || stage == "scoop" && phase == WorksiteJob.ScoopDeliverPhase);
    }

    [Serializable]
    sealed class Status
    {
        public string state, stage, message, phaseName, stepId;
        public int episode, phase;
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
    static void StartIfRequested()
    {
        var args = Environment.GetCommandLineArgs();
        int index = Array.IndexOf(args, "-worksiteTrain");
        if (index < 0) return;
        try
        {
            Run(args[index + 1]);
            Application.Quit(0);
        }
        catch (Exception e)
        {
            Debug.LogError($"WORKSITE ERROR {e}");
            Application.Quit(1);
        }
    }

    public static void Run(string configPath)
    {
        var settings = new Settings();
        JsonUtility.FromJsonOverwrite(File.ReadAllText(configPath), settings);
        int first = WorksiteJob.StageIndex(settings.stage);
        if (settings.fee && (!WorksiteJob.SupportsFeeTraining(settings.stage, settings.phase) || settings.autoAdvance ||
            settings.additionalEpisodes < 1 || settings.saveEvery < 1))
            throw new ArgumentException("Unity FEE training requires 4A-5, 4A-6 or 4B-1 and positive additionalEpisodes and saveEvery.");
        if (settings.fee && settings.stage == "scoop" && string.IsNullOrWhiteSpace(settings.resumeFrom))
            throw new ArgumentException("Unity scoop fine-tuning requires a FEE scoop checkpoint.");
        var stagePhases = WorksiteJob.PhaseNames(settings.stage, settings.fee);
        if (settings.phase < 0 || settings.phase > stagePhases.Length)
            throw new ArgumentException($"Phase must be 1–{stagePhases.Length} for {settings.stage}. Omit it to follow the curriculum.");
        bool singlePhase = settings.phase != 0;
        if (singlePhase && settings.autoAdvance)
            throw new ArgumentException("Choose a single phase or AutoAdvance.");
        if (settings.evalEpisodes != EvaluationEpisodes)
            throw new ArgumentException($"Worksite promotion uses exactly {EvaluationEpisodes} evaluation episodes.");
        if (string.IsNullOrWhiteSpace(settings.project) || !Directory.Exists(settings.project) ||
            settings.episodes < 1 || settings.workers < 1 || settings.batchSize < 1 ||
            settings.evalEvery < (settings.fee ? 0 : 1) || !float.IsFinite(settings.seconds) ||
            settings.seconds <= 0 || !float.IsFinite(settings.timeScale) || settings.timeScale <= 0 || settings.timeScale > 100)
            throw new ArgumentException("Invalid project, episode, worker, batch, evaluation or timing setting.");
        string selected = singlePhase ? $"_{WorksiteJob.StepId(settings.stage, settings.phase, settings.fee)}_{settings.stage}_{stagePhases[settings.phase - 1]}" : "";
        string runRoot = Path.Combine(Path.GetFullPath(settings.project), "UserSettings");
        runRoot = settings.fee
            ? Path.Combine(runRoot, "WorksiteFEE", "UnityRuns", WorksiteJob.StepId(settings.stage, settings.phase, true))
            : Path.Combine(runRoot, "WorksiteRuns");
        string suite = Directory.CreateDirectory(Path.Combine(runRoot,
            $"{DateTime.Now:yyyyMMdd-HHmmss}{selected}_seed{settings.seed}_{Guid.NewGuid():N}")).FullName;
        Debug.Log($"WORKSITE RUN {suite}");
        string stage = settings.stage;
        int committed = 0;
        RunInfo info = null;
        try
        {
            string requested = string.IsNullOrWhiteSpace(settings.resumeFrom) ? "" : Path.GetFullPath(settings.resumeFrom);
            string resume = requested;
            var prior = new RunInfo();
            if (settings.fee)
            {
                resume = PrepareFeeRun(suite, requested, settings);
            }
            else if (resume.Length > 0)
            {
                string manifest = Path.Combine(Path.GetDirectoryName(resume), "run.json");
                // A running trainer replaces its live policy.bin. Pin exactly the copy loaded
                // by this branch and stop its history at that model's committed episode.
                if (Directory.GetParent(Path.GetDirectoryName(resume))?.Name != "checkpoints")
                    resume = PinParent(suite, resume, settings.stage, prior, manifest);
                else if (File.Exists(manifest))
                    JsonUtility.FromJsonOverwrite(WorksiteRollout.ReadSharedText(manifest), prior);
            }
            string[] sources = { settings.drive, settings.pivot, settings.move, settings.scoop, settings.dump };
            if (settings.fee && settings.stage == "dump" && string.IsNullOrWhiteSpace(sources[3]) && requested.Length != 0)
            {
                string root = WorksiteFeeSoil.PolicyRunFolder(new FileInfo(requested).Directory).FullName;
                string bundledScoop = Path.Combine(root, "children", "scoop", PolicyName);
                if (File.Exists(bundledScoop)) sources[3] = bundledScoop;
            }
            string[] inherited = { prior.drive, prior.pivot, prior.move, prior.scoop, prior.dump };
            bool sameEvaluationRule = prior.evaluationRule == EvaluationRuleFor(settings.stage);
            for (int i = 0; i < sources.Length; i++)
            {
                // During automatic progression an earlier stage supplies its own immutable passed checkpoint.
                if (i >= first) { sources[i] = ""; continue; }
                if (sameEvaluationRule && string.IsNullOrWhiteSpace(sources[i])) sources[i] = inherited[i];
                if (!string.IsNullOrWhiteSpace(sources[i]))
                {
                    string child = WorksiteJob.Stages[i];
                    string target = settings.fee ? Path.Combine(suite, "children", child, PolicyName)
                        : Path.Combine(suite, "frozen", child + ".bin");
                    Directory.CreateDirectory(Path.GetDirectoryName(target));
                    if (settings.fee)
                        DigOnlyPpoPolicy.LoadWorksite(Path.GetFullPath(sources[i]), child, fee: true).Save(target);
                    else
                    {
                        File.Copy(Path.GetFullPath(sources[i]), target);
                        DigOnlyPpoPolicy.LoadWorksite(target, child);
                    }
                    sources[i] = target;
                }
            }
            if (first == WorksiteJob.MoveIndex || (first == 1 && settings.autoAdvance)) Require(sources[0], "drive");
            if (first == WorksiteJob.MoveIndex) Require(sources[1], "pivot");
            if (first == 4) Require(sources[3], "scoop");
            AtomicText(Path.Combine(suite, "settings.json"), JsonUtility.ToJson(settings, true));
            int evalJobs = settings.evalEvery > 0 ? settings.evalEpisodes : 0;
            using var pool = new Pool(suite, Math.Min(settings.workers, Math.Max(settings.batchSize, evalJobs)));
            for (int i = first; i < WorksiteJob.Stages.Length; i++)
            {
                stage = WorksiteJob.Stages[i];
                string directory = settings.fee ? suite : Directory.CreateDirectory(Path.Combine(suite, stage)).FullName;
                var model = resume.Length > 0 ? DigOnlyPpoPolicy.LoadWorksite(resume, stage, settings.fee) :
                    DigOnlyPpoPolicy.CreateWorksite(stage, Seed(settings.seed, i, 0, false), settings.fee);
                committed = model.Episodes;
                string[] phases = WorksiteJob.PhaseNames(stage, settings.fee);
                info = new RunInfo { stage = stage, parentCheckpoint = resume, requestedCheckpoint = requested, startingEpisode = committed, settings = settings,
                    observationCount = settings.fee ? WorksiteFeeSoil.Inputs : WorksiteJob.Inputs,
                    actionCount = settings.fee ? WorksiteFeeSoil.PrimitiveActions : WorksiteJob.Actions(stage),
                    evaluationRule = EvaluationRuleFor(stage),
                    scoopAlignmentRule = stage == "scoop" ? ScoopAlignmentRule : null,
                    scoopHoldRule = stage == "scoop" || stage == "dump" ? ScoopHoldRule : null,
                    phasePassedAt = resume.Length > 0 && sameEvaluationRule ? prior.phasePassedAt : null,
                    drive = sources[0], pivot = sources[1], move = sources[2], scoop = sources[3], dump = sources[4] };
                // The earlier alignment test could pass while backing out of reach.
                if (stage == "scoop" && prior.scoopAlignmentRule != ScoopAlignmentRule && info.phasePassedAt?.Length > 0)
                    info.phasePassedAt[0] = 0;
                // Phase five previously tested a half-second hold. Preserve earlier phase results.
                if (stage == "scoop" && prior.scoopHoldRule != ScoopHoldRule && info.phasePassedAt?.Length >= WorksiteJob.ScoopHoldPhase)
                    info.phasePassedAt[WorksiteJob.ScoopHoldPhase - 1] = 0;
                RestorePhase(info, stage, committed, settings.phase);
                // Repeating or revisiting an earlier step starts a new branch of this policy.
                // Later evaluations of the parent do not certify the weights we are about to update.
                if (singlePhase || info.phasePassedAt[info.phase - 1] == 0)
                    Array.Clear(info.phasePassedAt, info.phase - 1, phases.Length - info.phase + 1);
                bool passed = info.phasePassedAt.All(ep => ep > 0);
                if (!passed && committed >= settings.episodes)
                    throw new ArgumentException($"Target {settings.episodes} must exceed {stage}'s checkpoint episode {committed}.");
                AtomicText(Path.Combine(directory, "run.json"), JsonUtility.ToJson(info, true));
                string checkpoint = Path.Combine(directory, PolicyName);
                model.Save(checkpoint);
                string csv = Path.Combine(directory, "episodes.csv");
                Debug.Log($"WORKSITE CSV {csv}");
                using var episodes = NewCsv(csv,
                    "episode,reward,success,end,distance_m,bearing_error_deg,payload_a_m3,deposited_a_m3,cut_m3,peak_lift_m,start_dump_load_m3,elapsed_s,phase,phase_name,phase_score,step_id,layout_seed,initial_distance_m,initial_bearing_deg,pivot_rear_contact,pivot_edge_contacts,pivot_rear_contact_reward,pivot_edge_penalty,scoop_aim_progress_reward,scoop_aim_worsening_penalty,pivot_side_tilt_penalty,scoop_anchored_aim_deg,scoop_live_aim_deg,scoop_cut_radius_m,scoop_chassis_stopped" +
                    (settings.fee ? ",unit_weight_kn_m3,density_kg_m3,cohesion_pa,phi_deg,delta_rad" : "") +
                    (info.TracksFeeDelivery ? ",dump_approach_reward,peak_dump_entry_load_m3" : ""));
                using var evaluations = NewCsv(Path.Combine(directory, "evaluations.csv"), "episode,successes,trials,success_rate,passed,phase,phase_name,mean_phase_score,step_id,gate_metric,gate_threshold");
                bool paused = false;
                int milestone = settings.fee ? settings.saveEvery : Milestone;
                while (committed < settings.episodes && !passed)
                {
                    Signal(suite, "training", info, committed, $"target={settings.episodes}");
                    // Split even when a batch would cross a checkpoint or evaluation boundary.
                    int untilEval = settings.evalEvery > 0 ? settings.evalEvery - committed % settings.evalEvery : int.MaxValue;
                    int count = Math.Min(settings.batchSize, Math.Min(settings.episodes - committed,
                        Math.Min(milestone - committed % milestone, untilEval)));
                    var results = pool.Collect(settings, info, checkpoint, committed, count, false);
                    var trajectories = results.Select(r => r.steps).ToList();
                    if (settings.fee && stage == "dump")
                        Debug.Log($"WORKSITE 4B-1 episode={committed + count} handoffs={results.Count(r => r.metrics.start_dump_load_m3 > 0)}/{count} rollouts={trajectories.Count(steps => steps.Count > 0)}/{count}");
                    if (info.TracksFeeDelivery && stage == "scoop")
                        Debug.Log($"WORKSITE 4A-6 episode={committed + count} qualified={results.Count(r => r.metrics.start_dump_load_m3 > 0)}/{count} successes={results.Count(r => r.success)}/{count}");
                    model.Train(trajectories, count);
                    for (int j = 0; j < count; j++)
                    {
                        int episode = committed + j + 1;
                        LogEpisode(episodes, episode, results[j], info, Seed(settings.seed, i, episode, false));
                    }
                    episodes.Flush();
                    model.Save(checkpoint);
                    committed = model.Episodes;
                    bool promoted = false;
                    if (settings.evalEvery > 0 && (committed % settings.evalEvery == 0 || committed == settings.episodes))
                    {
                        Signal(suite, "evaluating", info, committed, $"held-out episodes={settings.evalEpisodes}");
                        var tests = pool.Collect(settings, info, checkpoint, committed, settings.evalEpisodes, true);
                        int successes = tests.Count(r => r.success);
                        double score = tests.Average(r => (double)r.metrics.phase_score);
                        promoted = PassesEvaluation(tests.Length, successes, score);
                        evaluations.WriteLine(FormattableString.Invariant(
                            $"{committed},{successes},{tests.Length},{(double)successes / tests.Length:R},{(promoted ? 1 : 0)},{info.phase},{info.phaseName},{score:R},{info.stepId},{GateMetric},{PassPercent / 100d:R}"));
                        evaluations.Flush();
                        Debug.Log($"WORKSITE EVAL {info.stepId} {stage}/{info.phaseName} episode={committed} mean_score={score:P1} successes={successes}/{tests.Length} gate={GateMetric} threshold={PassPercent}% passed={promoted}");
                        if (promoted)
                        {
                            info.phasePassedAt[info.phase - 1] = committed;
                            passed = info.phasePassedAt.All(ep => ep > 0);
                            RestorePhase(info, stage, committed, settings.phase);
                            AtomicText(Path.Combine(directory, "run.json"), JsonUtility.ToJson(info, true));
                            paused = !passed && !settings.autoAdvance;
                        }
                    }
                    // Snapshot after evaluation so a milestone that also passes a phase resumes in the next one.
                    if (committed % milestone == 0 || promoted) Snapshot(directory, committed);
                    if (paused) break;
                }
                string final = Snapshot(directory, committed);
                sources[i] = final;
                resume = "";
                requested = "";
                var outcome = passed ? "passed" : paused ? "phase_passed" : "limit";
                Signal(suite, outcome, info, committed, final);
                if (!passed || !settings.autoAdvance || i == WorksiteJob.Stages.Length - 1)
                {
                    Debug.Log($"WORKSITE END {outcome} {info.stepId} {stage} phase={info.phaseName} episode={committed} checkpoint={final}");
                    return;
                }
            }
        }
        catch (Exception e)
        {
            Signal(suite, "failed", info ?? new RunInfo { stage = stage }, committed, e.GetBaseException().Message);
            throw;
        }
    }

    static bool PassesEvaluation(int trials, int successes, double meanScore)
    {
        if (trials != EvaluationEpisodes) throw new ArgumentException("An incomplete evaluation cannot certify a phase.");
        // Individual phase scores are stored as floats, including the exact boundary as 0.95f.
        return successes >= EvaluationEpisodes * PassPercent / 100 && meanScore >= PassPercent / 100f;
    }

    static void Require(string path, string stage)
    {
        if (string.IsNullOrWhiteSpace(path)) throw new ArgumentException($"Pass the trained {stage} checkpoint for this stage.");
    }

    static void RestorePhase(RunInfo info, string stage, int cutoff, int selection)
    {
        bool fee = info.settings?.fee == true;
        string[] phases = WorksiteJob.PhaseNames(stage, fee);
        info.phasePassedAt ??= new int[phases.Length]; // Without recorded phase history, start at the first component.
        if (info.phasePassedAt.Length != phases.Length)
            throw new InvalidDataException($"Unexpected curriculum for {stage} in checkpoint run.json.");
        int previous = 0;
        for (int i = 0; i < phases.Length; i++)
        {
            int episode = info.phasePassedAt[i];
            // A live parent may have passed a newer phase after its policy.bin was copied.
            if (episode > cutoff) info.phasePassedAt[i] = 0;
            else if (episode != 0)
            {
                // A user can start at any numbered step. Zero entries remain unassessed.
                if (episode <= previous)
                    throw new InvalidDataException($"Invalid phase history for {stage} in checkpoint run.json.");
                previous = episode;
            }
        }
        int firstMissing = Array.IndexOf(info.phasePassedAt, 0);
        info.phase = selection != 0 ? selection : firstMissing >= 0 ? firstMissing + 1 : phases.Length;
        info.stepId = WorksiteJob.StepId(stage, info.phase, fee);
        info.phaseName = phases[info.phase - 1];
    }

    static string PrepareFeeRun(string suite, string source, Settings settings)
    {
        var model = source.Length == 0 ? null : DigOnlyPpoPolicy.LoadWorksite(source, settings.stage, fee: true);
        settings.episodes = checked((model?.Episodes ?? 0) + settings.additionalEpisodes);
        string archived = WorksiteFeeSoil.ReadPolicySettings(source);
        string soil;
        if (!string.IsNullOrWhiteSpace(settings.feeSettings))
            soil = File.ReadAllText(Path.GetFullPath(settings.feeSettings));
        else
        {
            if (archived == null && settings.stage == "scoop")
                throw new FileNotFoundException("Missing fee-settings.json for the source checkpoint. Supply its full soil settings with -FeeSettings.");
            string defaultJson = Resources.Load<TextAsset>("WorksiteFEE/settings").text;
            var sourceSettings = JsonNode.Parse(archived ?? defaultJson).AsObject();
            var defaults = JsonNode.Parse(defaultJson).AsObject();
            foreach (string key in new[] { "interface_friction_rad_range", "failure_angle_model" })
                if (!sourceSettings.ContainsKey(key)) sourceSettings[key] = defaults[key].DeepClone();
            var training = JsonNode.Parse(File.ReadAllText(Path.Combine(settings.project,
                "Training", "WorksiteFEE", "soil-training.json"))).AsObject();
            foreach (string key in new[] { "profiles", "unit_weight_kn_m3_range", "failure_angle_reference",
                                           "zone_area_scale", "zone_min_gap_m", "mound_radius_scale", "pit_depth_scale",
                                           "swing_rate_deg_s", "turn_rate_deg_s", "match_track_turn_rate" })
                sourceSettings[key] = training[key]?.DeepClone() ?? throw new InvalidDataException($"Training soil is missing {key}.");
            if (settings.stage == "scoop" && settings.phase == WorksiteJob.ScoopDeliverPhase &&
                !sourceSettings.ContainsKey("mound_height_m"))
                sourceSettings["mound_height_m"] = training["mound_height_m"]?.DeepClone();
            soil = sourceSettings.ToJsonString();
        }
        AtomicText(Path.Combine(suite, "fee-settings.json"), soil);
        if (model == null) return "";
        string parent = Directory.CreateDirectory(Path.Combine(suite, "parent")).FullName;
        string pinned = Path.Combine(parent, PolicyName);
        model.Save(pinned);
        AtomicText(Path.Combine(parent, "fee-settings.json"), archived ?? soil);
        return pinned;
    }

    static string PinParent(string suite, string source, string stage, RunInfo prior, string manifest)
    {
        string directory = Directory.CreateDirectory(Path.Combine(suite, "parent")).FullName;
        string path = Path.Combine(directory, PolicyName);
        File.Copy(source, path);
        int cutoff = DigOnlyPpoPolicy.LoadWorksite(path, stage).Episodes;
        if (File.Exists(manifest)) JsonUtility.FromJsonOverwrite(WorksiteRollout.ReadSharedText(manifest), prior);
        prior.stage = stage;
        RestorePhase(prior, stage, cutoff, prior.settings?.phase ?? 0);
        string csv = Path.Combine(Path.GetDirectoryName(source), "episodes.csv");
        using var input = new StreamReader(new FileStream(csv, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete));
        using var output = new StreamWriter(Path.Combine(directory, "episodes.csv"), false, new UTF8Encoding(false));
        string header = input.ReadLine();
        if (header != "episode,reward" && !(header?.StartsWith("episode,reward,", StringComparison.Ordinal) ?? false))
            throw new InvalidDataException($"Missing worksite episode history in {csv}.");
        output.WriteLine(header);
        int last = prior.startingEpisode;
        while (last < cutoff)
        {
            string line = input.ReadLine();
            int comma = line?.IndexOf(',') ?? -1;
            if (comma < 1 || !int.TryParse(line.Substring(0, comma), out int number) || number != last + 1)
                throw new InvalidDataException($"Expected episode {last + 1} for checkpoint {source} in {csv}.");
            last = number;
            output.WriteLine(line);
        }
        AtomicText(Path.Combine(directory, "run.json"), JsonUtility.ToJson(prior, true));
        return path;
    }

    static StreamWriter NewCsv(string path, string header)
    {
        var stream = new StreamWriter(new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.Read),
                                      new UTF8Encoding(false));
        stream.WriteLine(header);
        stream.Flush();
        return stream;
    }

    static void LogEpisode(StreamWriter writer, int episode, WorksiteRollout r, RunInfo info, int layoutSeed)
    {
        var m = r.metrics;
        string reason = "\"" + r.end.Replace("\"", "\"\"") + "\"";
        writer.Write(FormattableString.Invariant(
            $"{episode},{r.totalReward:R},{(r.success ? 1 : 0)},{reason},{m.distance_m:R},{m.bearing_error_deg:R},{m.payload_a_m3:R},{m.deposited_a_m3:R},{m.cut_m3:R},{m.peak_lift_m:R},{m.start_dump_load_m3:R},{m.elapsed_s:R},{info.phase},{info.phaseName},{m.phase_score:R},{info.stepId},{layoutSeed},{m.initial_distance_m:R},{m.initial_bearing_deg:R},{(m.pivot_rear_contact ? 1 : 0)},{m.pivot_edge_contacts},{m.pivot_rear_contact_reward:R},{m.pivot_edge_penalty:R},{m.scoop_aim_progress_reward:R},{m.scoop_aim_worsening_penalty:R},{m.pivot_side_tilt_penalty:R},{m.scoop_anchored_aim_deg:R},{m.scoop_live_aim_deg:R},{m.scoop_cut_radius_m:R},{(m.scoop_chassis_stopped ? 1 : 0)}"));
        if (info.settings.fee)
            writer.Write(FormattableString.Invariant($",{m.unit_weight_kn_m3:R},{m.density_kg_m3:R},{m.cohesion_pa:R},{m.phi_deg:R},{m.delta_rad:R}"));
        if (info.TracksFeeDelivery)
            writer.Write(FormattableString.Invariant($",{m.dump_approach_reward:R},{m.peak_dump_entry_load_m3:R}"));
        writer.WriteLine();
    }

    static string Snapshot(string directory, int episode)
    {
        string target = Path.Combine(directory, "checkpoints", $"episode-{episode:D6}");
        if (!Directory.Exists(target))
        {
            string pending = Directory.CreateDirectory(target + ".pending").FullName;
            foreach (string file in new[] { PolicyName, "episodes.csv", "run.json" })
                File.Copy(Path.Combine(directory, file), Path.Combine(pending, file));
            string soil = Path.Combine(directory, "fee-settings.json");
            if (File.Exists(soil)) File.Copy(soil, Path.Combine(pending, "fee-settings.json"));
            Directory.Move(pending, target);
            Debug.Log($"WORKSITE CHECKPOINT {target}");
        }
        return Path.Combine(target, PolicyName);
    }

    static void Signal(string suite, string state, RunInfo info, int episode, string message)
    {
        AtomicText(Path.Combine(suite, "status.json"),
            JsonUtility.ToJson(new Status { state = state, stage = info.stage, episode = episode, message = message,
                phase = info.phase, phaseName = info.phaseName, stepId = info.stepId }));
        Debug.Log($"WORKSITE {state} {info.stepId} {info.stage}/{info.phaseName} {episode}: {message}");
    }

    public static void AtomicText(string path, string contents)
    {
        string tmp = path + ".tmp";
        File.WriteAllText(tmp, contents, new UTF8Encoding(false));
        WorksiteRollout.RetrySharing(() =>
        {
            if (File.Exists(path)) File.Replace(tmp, path, null);
            else File.Move(tmp, path);
        });
    }

    static int Seed(int seed, int stage, int episode, bool evaluation)
    {
        unchecked
        {
            // Disjoint training/evaluation inputs to an integer permutation for each stage.
            uint x = ((uint)episode << 1 | (evaluation ? 1u : 0u)) ^ (uint)seed ^ ((uint)stage * 0x9e3779b9u);
            x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
            return (int)x;
        }
    }

    sealed class Pool : IDisposable
    {
        readonly List<Process> players = new List<Process>();
        readonly List<string> boxes = new List<string>();

        public Pool(string suite, int workers)
        {
            using var central = Process.GetCurrentProcess();
            string executable = central.MainModule.FileName;
            try
            {
                for (int i = 0; i < workers; i++)
                {
                    string box = Directory.CreateDirectory(Path.Combine(suite, "workers", $"worker-{i:D2}")).FullName;
                    string log = Path.Combine(box, "player.log");
                    string args = $"-batchmode -nographics -job-worker-count 1 -logFile \"{log}\" -worksiteWorker \"{box}\" -worksiteParent {central.Id}";
                    var player = Process.Start(new ProcessStartInfo(executable, args) {
                        UseShellExecute = false, CreateNoWindow = true, WorkingDirectory = Path.GetDirectoryName(executable)
                    });
                    players.Add(player ?? throw new IOException("Could not launch worksite worker."));
                    boxes.Add(box);
                }
            }
            catch { Dispose(); throw; }
        }

        public WorksiteRollout[] Collect(Settings settings, RunInfo info, string checkpoint, int version, int count, bool evaluate)
        {
            int next = -1;
            var results = new WorksiteRollout[count];
            using var cancelled = new CancellationTokenSource();
            // One managed thread per active mailbox. A free worker immediately takes another
            // job from this immutable snapshot. No Unity scene or physics object crosses threads.
            Parallel.For(0, Math.Min(count, players.Count), slot =>
            {
                try
                {
                    int j;
                    while ((j = Interlocked.Increment(ref next)) < count)
                    {
                        cancelled.Token.ThrowIfCancellationRequested();
                        int ep = evaluate ? j + 1 : version + j + 1;
                        var job = new WorksiteJob { stage = info.stage, phase = info.phase, version = version, episode = ep, evaluate = evaluate,
                            fee = settings.fee, materialEpisode = settings.fee ? ep : 0,
                            seed = Seed(settings.seed, WorksiteJob.StageIndex(info.stage), ep, evaluate),
                            seconds = settings.seconds, timeScale = settings.timeScale, policy = checkpoint,
                            drive = info.drive, pivot = info.pivot, move = info.move, scoop = info.scoop, dump = info.dump };
                        string box = boxes[slot];
                        string result = Path.Combine(box, "result.bin");
                        AtomicText(Path.Combine(box, "job.json"), JsonUtility.ToJson(job));
                        var watch = Stopwatch.StartNew();
                        while (!File.Exists(result))
                        {
                            cancelled.Token.ThrowIfCancellationRequested();
                            string error = Path.Combine(box, "error.txt");
                            if (File.Exists(error)) throw new IOException($"Worker {slot} failed: {File.ReadAllText(error)}");
                            if (players[slot].HasExited || watch.Elapsed.TotalSeconds > Math.Max(600, settings.seconds * 8))
                                throw new IOException($"Worker {slot} exited or timed out. See {Path.Combine(box, "player.log")}");
                            Thread.Sleep(20);
                        }
                        WorksiteRollout.RetrySharing(() => results[j] = WorksiteRollout.Read(result, job));
                        WorksiteRollout.RetrySharing(() => File.Delete(result));
                    }
                }
                catch { cancelled.Cancel(); throw; }
            });
            return results;
        }

        public void Dispose()
        {
            foreach (string box in boxes) File.WriteAllText(Path.Combine(box, "stop"), "");
            foreach (var player in players)
            {
                try
                {
                    if (!player.WaitForExit(3000))
                    {
                        player.Kill();
                        player.WaitForExit(3000);
                    }
                }
                catch (InvalidOperationException) { }
                finally { player.Dispose(); }
            }
        }
    }
}
