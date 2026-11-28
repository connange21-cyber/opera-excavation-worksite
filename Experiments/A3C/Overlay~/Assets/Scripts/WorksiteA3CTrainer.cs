using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;
using UnityEngine;
using Debug = UnityEngine.Debug;

// The central process owns the global weights and Adam moments. Each worker keeps its own
// physics world, RNG and frozen copy of the actor/critic for one n-step rollout.
public static class WorksiteA3CTrainer
{
    const string Format = "worksite-a3c-v1";
    const string PolicyFile = "policy.bin";
    const string MarkerFile = "a3c.json";

    [Serializable]
    sealed class Settings
    {
        public string outputRoot, resumeFrom, stage = "pivot";
        public int phase = 2, episodes = 4, workers = 2, rolloutSteps = 20, seed = 42, checkpointEvery = 25;
        public float seconds = 60f, timeScale = 100f, learningRate = .0003f;
        public bool resumeA3c;
    }

    [Serializable]
    sealed class Marker
    {
        public string format, stage, checkpoint;
        public int phase, completed, updates, lastAssigned;
    }

    [Serializable]
    sealed class Status
    {
        public string state, checkpoint, message;
        public int startingEpisode, completed, target, updates, lastAssigned;
    }

    sealed class Actor
    {
        public int id, index, version;
        public string box;
        public Process process;
        public WorksiteJob job;
        public readonly Stopwatch lastActivity = Stopwatch.StartNew();
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
    static void StartIfRequested()
    {
        var args = Environment.GetCommandLineArgs();
        int index = Array.IndexOf(args, "-worksiteA3CTrain");
        if (index < 0) return;
        try
        {
            Run(args[index + 1]);
            Application.Quit(0);
        }
        catch (Exception error)
        {
            Debug.LogError("A3C ERROR " + error);
            Application.Quit(1);
        }
    }

    static void Run(string configPath)
    {
        var cfg = new Settings();
        JsonUtility.FromJsonOverwrite(File.ReadAllText(configPath), cfg);
        if (cfg.stage != "pivot" || cfg.phase != 2)
            throw new ArgumentException("This test runs worksite pivot phase 2 (2-2) only.");
        if (string.IsNullOrWhiteSpace(cfg.outputRoot) || cfg.episodes < 1 || cfg.workers < 1 ||
            cfg.rolloutSteps < 1 || cfg.checkpointEvery < 1 || !(cfg.seconds > 0f) || !float.IsFinite(cfg.seconds) ||
            !(cfg.timeScale > 0f && cfg.timeScale <= 100f) || !(cfg.learningRate > 0f) || !float.IsFinite(cfg.learningRate))
            throw new ArgumentException("Invalid A3C output path, episode count, worker count, rollout length or timing/learning settings.");
        cfg.outputRoot = Path.GetFullPath(cfg.outputRoot);
        Directory.CreateDirectory(cfg.outputRoot);
        if (Directory.EnumerateFileSystemEntries(cfg.outputRoot).Any())
            throw new IOException("A3C requires a new or empty output directory: " + cfg.outputRoot);
        // CreateNew prevents two simultaneous launches from sharing this run, even if both
        // checked for an empty output directory before either had published its first file.
        using var owner = new FileStream(Path.Combine(cfg.outputRoot, "run.lock"), FileMode.CreateNew, FileAccess.Write, FileShare.Read);
        var status = new Status { state = "starting" };
        var actors = new List<Actor>();
        Debug.Log("A3C RUN " + cfg.outputRoot);
        try
        {
            var model = Load(cfg, out int lastAssigned);
            status.startingEpisode = status.completed = model.Episodes;
            status.target = checked(status.completed + cfg.episodes);
            status.lastAssigned = lastAssigned;
            status.updates = model.A3CUpdateCount;
            int lastToAssign = checked(lastAssigned + cfg.episodes);
            WorksiteTrainer.AtomicText(Path.Combine(cfg.outputRoot, "settings.json"), JsonUtility.ToJson(cfg, true));
            using var episodes = NewCsv(cfg.outputRoot, "episodes.csv",
                "episode,reward,success,end,distance_m,bearing_error_deg,payload_a_m3,deposited_a_m3,cut_m3,peak_lift_m,start_dump_load_m3,elapsed_s,phase,phase_name,phase_score,step_id,layout_seed,initial_distance_m,initial_bearing_deg,pivot_rear_contact,pivot_edge_contacts,pivot_rear_contact_reward,pivot_edge_penalty,assignment,worker,updates,wall_s,pivot_side_tilt_penalty");
            using var updates = NewCsv(cfg.outputRoot, "updates.csv",
                "update,worker,assignment,chunk,behavior_version,staleness,steps,terminal,completed_before,wall_s");
            Snapshot(cfg, model, status);
            status.state = "training";
            WriteStatus(cfg, status);
            var clock = Stopwatch.StartNew();
            for (int i = 0; i < Math.Min(cfg.workers, cfg.episodes); ++i)
                actors.Add(LaunchActor(cfg, i));
            while (status.completed < status.target)
            {
                bool progress = false;
                foreach (var actor in actors)
                {
                    if (actor.job == null && status.lastAssigned < lastToAssign)
                    {
                        Assign(cfg, actor, model, ++status.lastAssigned);
                        progress = true;
                    }
                    if (actor.job == null) continue;
                    string error = Path.Combine(actor.box, "error.txt");
                    if (File.Exists(error)) throw new IOException($"Worker {actor.id}: {WorksiteRollout.ReadSharedText(error)}");
                    if (actor.process.HasExited || actor.lastActivity.Elapsed.TotalSeconds > Math.Max(600, cfg.seconds * 8))
                        throw new IOException($"Worker {actor.id} exited or timed out. See {Path.Combine(actor.box, "player.log")}");
                    string packet = Path.Combine(actor.box, WorksiteA3CIpc.ChunkFile);
                    if (!File.Exists(packet)) continue;
                    WorksiteA3CIpc.Chunk chunk = null;
                    WorksiteRollout.RetrySharing(() => chunk = WorksiteA3CIpc.ReadChunk(actor.box, model.A3CWeightCount));
                    if (chunk.episode != actor.job.episode || chunk.phase != cfg.phase || chunk.seed != actor.job.seed ||
                        chunk.index != actor.index + 1 || chunk.version != actor.version ||
                        chunk.steps < 0 || chunk.steps > cfg.rolloutSteps || (!chunk.terminal && chunk.steps != cfg.rolloutSteps))
                        throw new InvalidDataException($"Worker {actor.id} sent an unexpected episode, chunk, length or behavior version.");
                    // Dequeue before applying. Only this thread mutates the global model and
                    // the worker cannot produce its next chunk until it consumes this ACK.
                    WorksiteRollout.RetrySharing(() => File.Delete(packet));
                    int previous = model.A3CUpdateCount;
                    if (chunk.steps > 0) model.A3CApply(chunk.gradient, cfg.learningRate);
                    status.updates = model.A3CUpdateCount;
                    actor.index = chunk.index;
                    actor.version = status.updates;
                    WorksiteA3CIpc.WriteAck(actor.box, chunk.episode, chunk.index, actor.version, model.A3CCopyWeights());
                    actor.lastActivity.Restart();
                    progress = true;
                    updates.WriteLine(FormattableString.Invariant(
                        $"{status.updates},{actor.id},{chunk.episode},{chunk.index},{chunk.version},{previous - chunk.version},{chunk.steps},{(chunk.terminal ? 1 : 0)},{status.completed},{clock.Elapsed.TotalSeconds:F3}"));
                    if (!chunk.terminal) continue;
                    ++status.completed;
                    model.A3CSetEpisodes(status.completed);
                    LogEpisode(episodes, status, actor, chunk, clock.Elapsed.TotalSeconds);
                    actor.job = null;
                    if ((status.completed - status.startingEpisode) % cfg.checkpointEvery == 0 || status.completed == status.target)
                        Snapshot(cfg, model, status);
                    WriteStatus(cfg, status);
                    Debug.Log($"A3C training 2-2 pivot/turn {status.completed}/{status.target} updates={status.updates}");
                }
                if (!progress) Thread.Sleep(3);
            }
            status.state = "complete";
            WriteStatus(cfg, status);
            Debug.Log($"A3C END completed={status.completed} updates={status.updates} checkpoint={status.checkpoint}");
        }
        catch (Exception error)
        {
            status.state = "failed";
            status.message = error.Message;
            WriteStatus(cfg, status);
            throw;
        }
        finally
        {
            foreach (var actor in actors)
                try { File.WriteAllText(Path.Combine(actor.box, "stop"), ""); }
                catch (IOException) { }
            foreach (var actor in actors)
            {
                try
                {
                    if (!actor.process.WaitForExit(3000))
                    {
                        actor.process.Kill();
                        actor.process.WaitForExit(3000);
                    }
                }
                catch (InvalidOperationException) { }
                finally { actor.process.Dispose(); }
            }
        }
    }

    static DigOnlyPpoPolicy Load(Settings cfg, out int lastAssigned)
    {
        if (string.IsNullOrWhiteSpace(cfg.resumeFrom))
        {
            if (cfg.resumeA3c) throw new ArgumentException("Select an A3C checkpoint for resumeA3c.");
            lastAssigned = 0;
            return DigOnlyPpoPolicy.CreateWorksite(cfg.stage, cfg.seed);
        }
        cfg.resumeFrom = Path.GetFullPath(cfg.resumeFrom);
        string source = cfg.resumeFrom;
        Marker marker = null;
        if (cfg.resumeA3c)
        {
            if (Path.GetFileName(source) != PolicyFile)
                throw new InvalidDataException("An A3C restart requires policy.bin and its a3c.json.");
            string directory = Path.GetDirectoryName(source);
            marker = ReadMarker(directory);
            if (!string.IsNullOrEmpty(marker.checkpoint))
            {
                // The root is a playback mirror. Its pointer names an already-published
                // immutable snapshot, so a concurrent checkpoint publication is harmless.
                source = Path.Combine(directory, marker.checkpoint);
                marker = ReadMarker(Path.GetDirectoryName(source));
            }
        }
        string pin = Path.Combine(Directory.CreateDirectory(Path.Combine(cfg.outputRoot, "parent")).FullName, PolicyFile);
        using (var input = new FileStream(source, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
        using (var output = new FileStream(pin, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            input.CopyTo(output);
        var model = DigOnlyPpoPolicy.LoadWorksite(pin, cfg.stage);
        if (cfg.resumeA3c)
        {
            if (marker.completed != model.Episodes || marker.updates != model.A3CUpdateCount || marker.lastAssigned < marker.completed)
                throw new InvalidDataException("A3C checkpoint metadata and policy disagree.");
            lastAssigned = marker.lastAssigned;
        }
        else
        {
            model.A3CResetOptimizer();
            lastAssigned = model.Episodes;
        }
        return model;
    }

    static Marker ReadMarker(string directory)
    {
        string path = Path.Combine(directory, MarkerFile);
        var marker = JsonUtility.FromJson<Marker>(WorksiteRollout.ReadSharedText(path));
        if (marker == null || marker.format != Format || marker.stage != "pivot" || marker.phase != 2)
            throw new InvalidDataException("Incompatible A3C checkpoint: " + path);
        return marker;
    }

    static Actor LaunchActor(Settings cfg, int id)
    {
        string box = Directory.CreateDirectory(Path.Combine(cfg.outputRoot, "workers", $"worker-{id:D2}")).FullName;
        using var self = Process.GetCurrentProcess();
        string exe = self.MainModule.FileName;
        string args = $"-batchmode -nographics -job-worker-count 1 -logFile \"{Path.Combine(box, "player.log")}\" " +
                      $"-worksiteWorker \"{box}\" -worksiteParent {self.Id} -worksiteA3CSteps {cfg.rolloutSteps}";
        var player = Process.Start(new ProcessStartInfo(exe, args) {
            UseShellExecute = false, CreateNoWindow = true, WorkingDirectory = Path.GetDirectoryName(exe)
        });
        return new Actor { id = id, box = box, process = player ?? throw new IOException("Could not start an A3C worker.") };
    }

    static void Assign(Settings cfg, Actor actor, DigOnlyPpoPolicy model, int assignment)
    {
        // This file is private to the worker, and is replaced only after its previous
        // episode has completed. It cannot change under an actor loading the starting state.
        string policy = Path.Combine(actor.box, "assignment-policy.bin");
        model.Save(policy);
        // Same training layouts as worksite PPO for the same pivot assignment and run seed.
        uint x = unchecked(((uint)assignment << 1) ^ (uint)cfg.seed ^ ((uint)WorksiteJob.StageIndex(cfg.stage) * 0x9e3779b9u));
        unchecked { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; }
        actor.job = new WorksiteJob { stage = cfg.stage, phase = cfg.phase, policy = policy,
            version = model.A3CUpdateCount, episode = assignment, seed = unchecked((int)x),
            seconds = cfg.seconds, timeScale = cfg.timeScale };
        actor.index = 0;
        actor.version = actor.job.version;
        WorksiteTrainer.AtomicText(Path.Combine(actor.box, "job.json"), JsonUtility.ToJson(actor.job));
        actor.lastActivity.Restart();
    }

    static void Snapshot(Settings cfg, DigOnlyPpoPolicy model, Status status)
    {
        string name = $"episode-{status.completed:D6}";
        string folder = Path.Combine(cfg.outputRoot, "checkpoints", name);
        string pending = Directory.CreateDirectory(folder + ".pending").FullName;
        var marker = new Marker { format = Format, stage = cfg.stage, phase = cfg.phase,
            completed = status.completed, updates = status.updates, lastAssigned = status.lastAssigned };
        model.Save(Path.Combine(pending, PolicyFile));
        WorksiteTrainer.AtomicText(Path.Combine(pending, MarkerFile), JsonUtility.ToJson(marker, true));
        Directory.Move(pending, folder);
        status.checkpoint = Path.Combine(folder, PolicyFile);
        model.Save(Path.Combine(cfg.outputRoot, PolicyFile));
        marker.checkpoint = Path.Combine("checkpoints", name, PolicyFile);
        WorksiteTrainer.AtomicText(Path.Combine(cfg.outputRoot, MarkerFile), JsonUtility.ToJson(marker, true));
    }

    static StreamWriter NewCsv(string root, string name, string header)
    {
        var writer = new StreamWriter(new FileStream(Path.Combine(root, name), FileMode.CreateNew, FileAccess.Write, FileShare.Read),
            new UTF8Encoding(false)) { AutoFlush = true };
        writer.WriteLine(header);
        return writer;
    }

    static void LogEpisode(StreamWriter writer, Status status, Actor actor, WorksiteA3CIpc.Chunk chunk, double wallSeconds)
    {
        var m = JsonUtility.FromJson<WorksiteRolloutMetrics>(chunk.metricsJson);
        if (m == null || !float.IsFinite(m.phase_score) || m.phase_score < 0 || m.phase_score > 1)
            throw new InvalidDataException("Invalid terminal phase score.");
        string end = "\"" + chunk.end.Replace("\"", "\"\"") + "\"";
        writer.WriteLine(FormattableString.Invariant(
            $"{status.completed},{chunk.totalReward:R},{(chunk.success ? 1 : 0)},{end},{m.distance_m:R},{m.bearing_error_deg:R},{m.payload_a_m3:R},{m.deposited_a_m3:R},{m.cut_m3:R},{m.peak_lift_m:R},{m.start_dump_load_m3:R},{m.elapsed_s:R},2,turn,{m.phase_score:R},2-2,{actor.job.seed},{m.initial_distance_m:R},{m.initial_bearing_deg:R},{(m.pivot_rear_contact ? 1 : 0)},{m.pivot_edge_contacts},{m.pivot_rear_contact_reward:R},{m.pivot_edge_penalty:R},{actor.job.episode},{actor.id},{status.updates},{wallSeconds:F3},{m.pivot_side_tilt_penalty:R}"));
    }

    static void WriteStatus(Settings cfg, Status status) =>
        WorksiteTrainer.AtomicText(Path.Combine(cfg.outputRoot, "status.json"), JsonUtility.ToJson(status, true));
}
