using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;
using UnityEngine;
using Debug = UnityEngine.Debug;

// Workers collect independent segments while this process owns the optimizer and publishes policies.
public sealed class WorksiteAppoTrainer
{
    const string PolicyFile = "policy.bin", MarkerFile = "appo.json", Format = "worksite-appo-v3";
    const string LegacyPivotFormat = "worksite-appo-pivot-rear-v2";

    [Serializable]
    sealed class Settings
    {
        public string outputRoot, resumeFrom, stage = "pivot", drive, pivot, scoop, pivotGoal;
        public int phase = 2, episodes = 1000, workers = 16, rolloutSteps = 20, seed = 42, checkpointEvery = 1000;
        public int batchSteps = 256, maxPolicyLag = 4, epochs = 3;
        public float seconds = 60f, timeScale = 100f, learningRate = .0001f, clipEpsilon = .2f;
    }

    [Serializable]
    sealed class Marker
    {
        public string format, stage, checkpoint, drive, pivot, scoop, pivotGoal, scoopAlignmentRule, parentCheckpoint;
        public int phase, completed, updates, lastAssigned, optimizerSteps, startingEpisode;
    }

    [Serializable]
    sealed class PpoParent
    {
        public string stage, evaluationRule;
        public int phase;
    }

    [Serializable]
    sealed class Status
    {
        public string state = "starting", checkpoint, message, stage, phaseName, stepId;
        public int phase, startingEpisode, completed, target, updates, lastAssigned, optimizerSteps;
        public long droppedSteps;
    }

    sealed class Worker
    {
        public int id, index, behaviorVersion;
        public Process process;
        public string box;
        public WorksiteJob job;
        public readonly Stopwatch lastActivity = Stopwatch.StartNew();
    }

    readonly Settings settings = new Settings();
    readonly Status status = new Status();
    readonly List<Worker> workers = new List<Worker>();
    readonly List<DigOnlyPpoPolicy.AppoRollout> batch = new List<DigOnlyPpoPolicy.AppoRollout>();
    readonly Stopwatch clock = new Stopwatch();
    int batchSteps, largestLag, lastToAssign;
    long lagSum;
    DigOnlyPpoPolicy model;
    string WeightsPath => Path.Combine(settings.outputRoot, "weights.bin");

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
    static void StartIfRequested()
    {
        var args = Environment.GetCommandLineArgs();
        int index = Array.IndexOf(args, "-worksiteAPPOTrain");
        if (index < 0) return;
        try
        {
            new WorksiteAppoTrainer().Run(args[index + 1]);
            Application.Quit(0);
        }
        catch (Exception error)
        {
            Debug.LogError("APPO ERROR " + error);
            Application.Quit(1);
        }
    }

    void Run(string configPath)
    {
        JsonUtility.FromJsonOverwrite(File.ReadAllText(configPath), settings);
        // The shared stage table excludes the combined, manual handoff demonstration.
        status.stepId = WorksiteJob.StepId(settings.stage, settings.phase);
        WorksiteJob.ValidatePivotGoal(settings.stage, settings.phase, settings.pivotGoal);
        if (string.IsNullOrWhiteSpace(settings.outputRoot) ||
            settings.episodes < 1 || settings.workers < 1 || settings.rolloutSteps < 1 || settings.checkpointEvery < 1 ||
            settings.batchSteps < 1 || settings.maxPolicyLag < 0 || settings.epochs < 1 ||
            !float.IsFinite(settings.seconds) || settings.seconds <= 0 || !(settings.timeScale > 0 && settings.timeScale <= 100) ||
            !float.IsFinite(settings.learningRate) || settings.learningRate <= 0 || !(settings.clipEpsilon > 0 && settings.clipEpsilon < 1))
            throw new ArgumentException("Invalid APPO checkpoint, output folder, timing or learning settings.");
        settings.outputRoot = Path.GetFullPath(settings.outputRoot);
        settings.resumeFrom = string.IsNullOrWhiteSpace(settings.resumeFrom) ? "" : Path.GetFullPath(settings.resumeFrom);
        status.stage = settings.stage;
        status.phase = settings.phase;
        status.phaseName = WorksiteJob.PhaseNames(settings.stage)[settings.phase - 1];
        Directory.CreateDirectory(settings.outputRoot);
        if (Directory.EnumerateFileSystemEntries(settings.outputRoot).Any())
            throw new IOException("APPO requires a new or empty run folder: " + settings.outputRoot);
        using var owner = new FileStream(Path.Combine(settings.outputRoot, "run.lock"), FileMode.CreateNew, FileAccess.Write, FileShare.Read);
        Debug.Log("APPO RUN " + settings.outputRoot);
        try
        {
            InitializePolicy();
            if (settings.stage == "move")
            {
                settings.drive = FreezeChild("drive", settings.drive);
                settings.pivot = FreezeChild("pivot", settings.pivot);
            }
            if (settings.stage == "dump")
                settings.scoop = FreezeChild("scoop", settings.scoop);
            status.target = checked(status.completed + settings.episodes);
            lastToAssign = checked(status.lastAssigned + settings.episodes);
            WriteJson("settings.json", settings);
            using var episodes = NewCsv("episodes.csv",
                "episode,reward,success,end,distance_m,bearing_error_deg,payload_a_m3,deposited_a_m3,cut_m3,peak_lift_m,start_dump_load_m3,elapsed_s,phase,phase_name,phase_score,step_id,layout_seed,initial_distance_m,initial_bearing_deg,pivot_rear_contact,pivot_edge_contacts,pivot_rear_contact_reward,pivot_edge_penalty,assignment,worker,updates,wall_s,pivot_side_tilt_penalty,pivot_supported_turn_deg,scoop_aim_progress_reward,scoop_aim_worsening_penalty,scoop_anchored_aim_deg,scoop_live_aim_deg,scoop_cut_radius_m,scoop_chassis_stopped");
            Debug.Log("APPO CSV " + Path.Combine(settings.outputRoot, "episodes.csv"));
            using var updates = NewCsv("updates.csv",
                "version,optimizer_steps,chunks,steps,mean_lag,max_lag,mean_importance,clip_fraction,dropped_steps_total,completed,wall_s");
            Checkpoint();
            WorksiteAppoIpc.PublishWeights(WeightsPath, status.updates, model.AppoCopyWeights());
            status.state = "training";
            WriteJson("status.json", status);
            clock.Start();
            for (int id = 0; id < Math.Min(settings.workers, settings.episodes); ++id)
                workers.Add(Launch(id));

            while (status.completed < status.target)
            {
                bool progress = false;
                foreach (var worker in workers)
                {
                    if (worker.job == null && status.lastAssigned < lastToAssign)
                        Assign(worker, ++status.lastAssigned);
                    if (worker.job != null && ReadNext(worker, episodes, updates))
                        progress = true;
                }
                if (!progress) Thread.Sleep(3);
            }
            status.state = "complete";
            WriteJson("status.json", status);
            Debug.Log($"APPO END completed={status.completed} updates={status.updates} checkpoint={status.checkpoint}");
        }
        catch (Exception error)
        {
            status.state = "failed";
            status.message = error.Message;
            WriteJson("status.json", status);
            throw;
        }
        finally
        {
            foreach (var worker in workers)
                try { File.WriteAllText(Path.Combine(worker.box, "stop"), ""); }
                catch (IOException) { }
            foreach (var worker in workers)
            {
                try
                {
                    if (!worker.process.WaitForExit(3000))
                    {
                        worker.process.Kill();
                        worker.process.WaitForExit(3000);
                    }
                }
                catch (InvalidOperationException) { }
                finally { worker.process.Dispose(); }
            }
        }
    }

    bool ReadNext(Worker worker, StreamWriter episodes, StreamWriter updates)
    {
        string error = Path.Combine(worker.box, "error.txt");
        if (File.Exists(error)) throw new IOException($"APPO worker {worker.id}: {WorksiteRollout.ReadSharedText(error)}");
        if (worker.process.HasExited || worker.lastActivity.Elapsed.TotalSeconds > Math.Max(600, settings.seconds * 8))
            throw new IOException($"APPO worker {worker.id} exited or timed out. See {Path.Combine(worker.box, "player.log")}");
        string path = WorksiteAppoIpc.ChunkPath(worker.box, worker.job.episode, worker.index + 1);
        if (!File.Exists(path)) return false;
        WorksiteAppoIpc.Chunk chunk = null;
        WorksiteRollout.RetrySharing(() => chunk = WorksiteAppoIpc.ReadChunk(path, settings.rolloutSteps, worker.job));
        int count = chunk.rollout.Steps.Count;
        if (chunk.index != worker.index + 1 || chunk.version < worker.behaviorVersion || chunk.version > status.updates ||
            (!chunk.terminal && count != settings.rolloutSteps))
            throw new InvalidDataException($"Unexpected APPO segment from worker {worker.id}.");
        WorksiteRollout.RetrySharing(() => File.Delete(path));
        worker.lastActivity.Restart();
        worker.index = chunk.index;
        worker.behaviorVersion = chunk.version;

        int lag = status.updates - chunk.version;
        if (lag > settings.maxPolicyLag)
            status.droppedSteps += count;
        else if (count > 0)
        {
            batch.Add(chunk.rollout);
            batchSteps += count;
            lagSum += (long)count * lag;
            largestLag = Math.Max(largestLag, lag);
        }

        bool save = false;
        if (chunk.terminal)
        {
            status.completed++;
            model.AppoSetEpisodes(status.completed);
            save = (status.completed - status.startingEpisode) % settings.checkpointEvery == 0 || status.completed == status.target;
        }
        // At a checkpoint include the final partial batch in the saved policy.
        if (batchSteps >= settings.batchSteps || (save && batchSteps > 0))
            UpdatePolicy(updates);
        if (chunk.terminal)
        {
            LogEpisode(episodes, worker, chunk);
            worker.job = null;
            if (save) Checkpoint();
            WriteJson("status.json", status);
            Debug.Log($"APPO training {status.stepId} {status.stage}/{status.phaseName} {status.completed}/{status.target} updates={status.updates}");
        }
        return true;
    }

    void UpdatePolicy(StreamWriter updates)
    {
        var stats = model.AppoTrain(batch, settings.learningRate, settings.clipEpsilon, settings.epochs);
        status.updates = checked(status.updates + 1);
        status.optimizerSteps = model.AppoUpdateCount;
        WorksiteAppoIpc.PublishWeights(WeightsPath, status.updates, model.AppoCopyWeights());
        updates.WriteLine(FormattableString.Invariant(
            $"{status.updates},{status.optimizerSteps},{batch.Count},{batchSteps},{(double)lagSum / batchSteps:F3},{largestLag},{stats.MeanImportance:R},{stats.ClipFraction:R},{status.droppedSteps},{status.completed},{clock.Elapsed.TotalSeconds:F3}"));
        batch.Clear();
        batchSteps = largestLag = 0;
        lagSum = 0;
    }

    void InitializePolicy()
    {
        string source = settings.resumeFrom;
        if (source.Length == 0)
        {
            model = DigOnlyPpoPolicy.CreateWorksite(settings.stage, LayoutSeed(0));
            return;
        }
        string directory = Path.GetDirectoryName(source);
        Marker marker = null;
        if (Path.GetFileName(source) == PolicyFile && File.Exists(Path.Combine(directory, MarkerFile)))
        {
            marker = ReadMarker(directory);
            if (!string.IsNullOrEmpty(marker.checkpoint))
            {
                // The playback mirror points to an immutable, already-published checkpoint.
                string pinned = Path.Combine("checkpoints", $"episode-{marker.completed:D6}", PolicyFile);
                if (!string.Equals(Path.GetFullPath(Path.Combine(directory, marker.checkpoint)), Path.GetFullPath(Path.Combine(directory, pinned)), StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("APPO checkpoint location does not match its episode.");
                source = Path.Combine(directory, pinned);
                var immutable = ReadMarker(Path.GetDirectoryName(source));
                if (!string.IsNullOrEmpty(immutable.checkpoint) || immutable.completed != marker.completed ||
                    immutable.phase != marker.phase || immutable.updates != marker.updates ||
                    immutable.optimizerSteps != marker.optimizerSteps || immutable.lastAssigned != marker.lastAssigned)
                    throw new InvalidDataException("APPO checkpoint markers disagree.");
                marker = immutable;
            }
        }
        else if (File.Exists(Path.Combine(directory, "run.json")))
        {
            var prior = JsonUtility.FromJson<PpoParent>(WorksiteRollout.ReadSharedText(Path.Combine(directory, "run.json")));
            string evaluationRule = settings.stage == "pivot" ? "worksite-mean95-and-success95-of100-pivot-rear-v2"
                                                            : "worksite-mean95-and-success95-of100-v1";
            if (prior == null || prior.stage != settings.stage || prior.phase < 1 || prior.phase > settings.phase ||
                prior.evaluationRule != evaluationRule)
                throw new InvalidDataException("PPO checkpoint has an incompatible stage, phase, or reward version: " + source);
        }
        string parent = Path.Combine(Directory.CreateDirectory(Path.Combine(settings.outputRoot, "parent")).FullName, PolicyFile);
        using (var input = new FileStream(source, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
        using (var output = new FileStream(parent, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            input.CopyTo(output);
        model = DigOnlyPpoPolicy.LoadWorksite(parent, settings.stage);
        status.startingEpisode = status.completed = model.Episodes;
        PinRewardHistory(source, parent, status.startingEpisode);
        status.optimizerSteps = model.AppoUpdateCount;
        status.lastAssigned = model.Episodes;
        if (marker == null) return;
        if (marker.completed != model.Episodes || marker.optimizerSteps != model.AppoUpdateCount ||
            marker.updates < 0 || marker.lastAssigned < marker.completed)
            throw new InvalidDataException("APPO policy and checkpoint metadata disagree.");
        status.updates = marker.updates;
        status.lastAssigned = marker.lastAssigned;
    }

    Marker ReadMarker(string directory)
    {
        string path = Path.Combine(directory, MarkerFile);
        var marker = JsonUtility.FromJson<Marker>(WorksiteRollout.ReadSharedText(path));
        if (marker == null || marker.stage != settings.stage || marker.phase < 1 || marker.phase > settings.phase ||
            (marker.format != Format && !(marker.format == LegacyPivotFormat && marker.stage == "pivot" && marker.phase <= 2)))
            throw new InvalidDataException("Incompatible APPO checkpoint: " + path);
        return marker;
    }

    // Preserve the portable episode/reward history of the actual input weights. Older APPO snapshots
    // kept their CSV only in the live run, which may already have advanced beyond this checkpoint.
    static void PinRewardHistory(string source, string pinnedPolicy, int cutoff)
    {
        var rewards = new SortedDictionary<int, string>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        int needed = cutoff;
        while (needed > 0 && seen.Add(Path.GetFullPath(source)))
        {
            string directory = Path.GetDirectoryName(source);
            var parentDir = Directory.GetParent(directory);
            string run = parentDir?.Name == "checkpoints" ? parentDir.Parent.FullName : directory;
            string csv = Path.Combine(directory, "episodes.csv");
            if (!File.Exists(csv)) csv = Path.Combine(run, "episodes.csv");
            int first = 0;
            if (File.Exists(csv))
            {
                using var input = new StreamReader(new FileStream(csv, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete));
                string header = input.ReadLine();
                if (header != "episode,reward" && !(header?.StartsWith("episode,reward,", StringComparison.Ordinal) ?? false))
                    throw new InvalidDataException("Invalid worksite episode history: " + csv);
                for (string line; (line = input.ReadLine()) != null;)
                {
                    var columns = line.Split(new[] { ',' }, 3);
                    if (columns.Length < 2 || !int.TryParse(columns[0], NumberStyles.None, CultureInfo.InvariantCulture, out int episode) || episode < 1)
                        throw new InvalidDataException("Invalid episode in " + csv);
                    if (episode > needed) break;
                    if (!double.TryParse(columns[1], NumberStyles.Float, CultureInfo.InvariantCulture, out double reward) || !double.IsFinite(reward))
                        throw new InvalidDataException("Invalid reward in " + csv);
                    if (first == 0) first = episode;
                    rewards.Add(episode, columns[1]);
                    if (episode == needed) break;
                }
            }
            if (first == 1) break;
            if (first > 1) needed = first - 1;
            string manifest = Path.Combine(directory, "run.json");
            if (!File.Exists(manifest)) manifest = Path.Combine(run, "run.json");
            if (File.Exists(manifest))
            {
                Marker previous = JsonUtility.FromJson<Marker>(WorksiteRollout.ReadSharedText(manifest));
                if (string.IsNullOrEmpty(previous.parentCheckpoint)) break;
                needed = Math.Min(needed, previous.startingEpisode);
                source = Path.Combine(Path.GetDirectoryName(manifest), previous.parentCheckpoint);
            }
            else
            {
                string config = Path.Combine(run, "settings.json");
                if (!File.Exists(config)) break;
                string previous = JsonUtility.FromJson<Settings>(WorksiteRollout.ReadSharedText(config)).resumeFrom;
                if (string.IsNullOrEmpty(previous)) break;
                source = Path.Combine(run, previous);
            }
        }
        string target = Path.Combine(Path.GetDirectoryName(pinnedPolicy), "episodes.csv");
        using var output = new StreamWriter(target, false, new UTF8Encoding(false));
        output.WriteLine("episode,reward");
        foreach (var item in rewards) output.WriteLine(FormattableString.Invariant($"{item.Key},{item.Value}"));
        if (rewards.Count != cutoff)
            Debug.LogWarning($"APPO HISTORY parent checkpoint {cutoff} has {rewards.Count} recorded rewards. Missing episodes are omitted: {source}");
    }

    string FreezeChild(string stage, string path)
    {
        if (string.IsNullOrWhiteSpace(path))
            throw new InvalidDataException($"{settings.stage} requires a frozen {stage} policy.");
        string directory = Directory.CreateDirectory(Path.Combine(settings.outputRoot, "children", stage)).FullName;
        string target = Path.Combine(directory, PolicyFile);
        using (var input = new FileStream(Path.GetFullPath(path), FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
        using (var output = new FileStream(target, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            input.CopyTo(output);
        DigOnlyPpoPolicy.LoadWorksite(target, stage);
        return target;
    }

    Worker Launch(int id)
    {
        string box = Directory.CreateDirectory(Path.Combine(settings.outputRoot, "workers", $"worker-{id:D2}")).FullName;
        using var self = Process.GetCurrentProcess();
        string exe = self.MainModule.FileName;
        string args = $"-batchmode -nographics -job-worker-count 1 -logFile \"{Path.Combine(box, "player.log")}\" " +
                      $"-worksiteWorker \"{box}\" -worksiteParent {self.Id} -worksiteAppoSteps {settings.rolloutSteps} -worksiteAppoWeights \"{WeightsPath}\"";
        var process = Process.Start(new ProcessStartInfo(exe, args) {
            UseShellExecute = false, CreateNoWindow = true, WorkingDirectory = Path.GetDirectoryName(exe)
        });
        return new Worker { id = id, box = box, process = process ?? throw new IOException("Could not start APPO worker.") };
    }

    int LayoutSeed(int assignment)
    {
        // Same layout-seed permutation as the training branch of WorksiteTrainer.Seed.
        unchecked
        {
            uint x = ((uint)assignment << 1) ^ (uint)settings.seed ^ ((uint)WorksiteJob.StageIndex(settings.stage) * 0x9e3779b9u);
            x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
            return (int)x;
        }
    }

    void Assign(Worker worker, int assignment)
    {
        string policy = Path.Combine(worker.box, "assignment-policy.bin");
        model.Save(policy);
        worker.job = new WorksiteJob { stage = settings.stage, phase = settings.phase, policy = policy,
            pivotGoal = settings.pivotGoal,
            drive = settings.drive, pivot = settings.pivot, scoop = settings.scoop,
            version = status.updates, episode = assignment, seed = LayoutSeed(assignment), seconds = settings.seconds, timeScale = settings.timeScale };
        worker.index = 0;
        worker.behaviorVersion = status.updates;
        WorksiteTrainer.AtomicText(Path.Combine(worker.box, "job.json"), JsonUtility.ToJson(worker.job));
        worker.lastActivity.Restart();
    }

    void Checkpoint()
    {
        string name = $"episode-{status.completed:D6}";
        string folder = Path.Combine(settings.outputRoot, "checkpoints", name);
        string pending = Directory.CreateDirectory(folder + ".pending").FullName;
        var marker = new Marker { format = Format, stage = settings.stage, phase = settings.phase,
            pivotGoal = settings.pivotGoal,
            completed = status.completed, updates = status.updates, lastAssigned = status.lastAssigned, optimizerSteps = model.AppoUpdateCount };
        model.Save(Path.Combine(pending, PolicyFile));
        using (var csv = new FileStream(Path.Combine(settings.outputRoot, "episodes.csv"), FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
        using (var snapshot = new FileStream(Path.Combine(pending, "episodes.csv"), FileMode.CreateNew, FileAccess.Write, FileShare.None))
            csv.CopyTo(snapshot);
        WriteMarker(pending, marker);
        Directory.Move(pending, folder);
        status.checkpoint = Path.Combine(folder, PolicyFile);
        model.Save(Path.Combine(settings.outputRoot, PolicyFile));
        marker.checkpoint = Path.Combine("checkpoints", name, PolicyFile);
        WriteMarker(settings.outputRoot, marker);
    }

    void WriteMarker(string directory, Marker marker)
    {
        marker.startingEpisode = status.startingEpisode;
        marker.parentCheckpoint = settings.resumeFrom.Length == 0 ? "" :
            Path.GetRelativePath(directory, Path.Combine(settings.outputRoot, "parent", PolicyFile));
        marker.scoopAlignmentRule = settings.stage == "scoop" ? WorksiteTrainer.ScoopAlignmentRule : null;
        // The whole run remains portable; snapshots reference the same immutable children.
        if (settings.stage == "move")
        {
            marker.drive = Path.GetRelativePath(directory, settings.drive);
            marker.pivot = Path.GetRelativePath(directory, settings.pivot);
        }
        if (settings.stage == "dump")
            marker.scoop = Path.GetRelativePath(directory, settings.scoop);
        string json = JsonUtility.ToJson(marker, true);
        WorksiteTrainer.AtomicText(Path.Combine(directory, "run.json"), json);
        WorksiteTrainer.AtomicText(Path.Combine(directory, MarkerFile), json);
    }

    StreamWriter NewCsv(string name, string header)
    {
        var writer = new StreamWriter(new FileStream(Path.Combine(settings.outputRoot, name), FileMode.CreateNew, FileAccess.Write, FileShare.Read),
            new UTF8Encoding(false)) { AutoFlush = true };
        writer.WriteLine(header);
        return writer;
    }

    void LogEpisode(StreamWriter writer, Worker worker, WorksiteAppoIpc.Chunk chunk)
    {
        var m = JsonUtility.FromJson<WorksiteRolloutMetrics>(chunk.metricsJson);
        if (m == null || !float.IsFinite(m.phase_score) || m.phase_score < 0 || m.phase_score > 1)
            throw new InvalidDataException("Invalid terminal phase score.");
        string end = "\"" + chunk.end.Replace("\"", "\"\"") + "\"";
        writer.WriteLine(FormattableString.Invariant(
            $"{status.completed},{chunk.totalReward:R},{(chunk.success ? 1 : 0)},{end},{m.distance_m:R},{m.bearing_error_deg:R},{m.payload_a_m3:R},{m.deposited_a_m3:R},{m.cut_m3:R},{m.peak_lift_m:R},{m.start_dump_load_m3:R},{m.elapsed_s:R},{status.phase},{status.phaseName},{m.phase_score:R},{status.stepId},{worker.job.seed},{m.initial_distance_m:R},{m.initial_bearing_deg:R},{(m.pivot_rear_contact ? 1 : 0)},{m.pivot_edge_contacts},{m.pivot_rear_contact_reward:R},{m.pivot_edge_penalty:R},{worker.job.episode},{worker.id},{status.updates},{clock.Elapsed.TotalSeconds:F3},{m.pivot_side_tilt_penalty:R},{m.pivot_supported_turn_deg:R},{m.scoop_aim_progress_reward:R},{m.scoop_aim_worsening_penalty:R},{m.scoop_anchored_aim_deg:R},{m.scoop_live_aim_deg:R},{m.scoop_cut_radius_m:R},{(m.scoop_chassis_stopped ? 1 : 0)}"));
    }

    void WriteJson(string filename, object data) =>
        WorksiteTrainer.AtomicText(Path.Combine(settings.outputRoot, filename), JsonUtility.ToJson(data, true));
}
