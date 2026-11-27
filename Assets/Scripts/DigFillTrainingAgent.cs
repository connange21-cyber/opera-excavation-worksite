using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;

// Each decision moves one existing drive or holds all four. Unity's solver moves the machine.
public sealed class DigFillTrainingAgent : MonoBehaviour
{
    [Min(0.001f), Tooltip("Cubic metres per PPO reward point and full-bucket goal for the delivery task.")]
    public float oneBucketM3 = 0.075f;
    [Min(5f)] public float episodeSeconds = 120f;
    [Range(0.1f, 2f)] public float decisionSeconds = 0.4f;
    [Min(1)] public int successesPerStage = 5;
    public int seed = 12345;
    public const int DefaultAreas = 4, MaxAreas = 9999;
    [Range(1, MaxAreas)] public int parallelAreas = DefaultAreas;
    const int DigOnlyCheckpointInterval = 1000;

    public int Episodes => digPolicy?.Episodes ?? policy?.Episodes ?? 0;
    public int Successes => policy?.Successes ?? 0;
    public float Elapsed { get; private set; }
    public float GoalVolume { get; private set; }
    public string Error { get; private set; }
    public string SaveDirectory { get; private set; }

    int episodeLimit;
    bool playingPolicy, manualTrial;
    int manualAction;
    int layoutSeed;
    public bool PlaybackFinished => playingPolicy && terminal;
    public bool ManualTrialFinished => manualTrial && terminal;
    public bool ExperimentFinished => episodeLimit > 0 && Episodes >= episodeLimit;

    public void ConfigureManualTrial(float seconds)
    {
        if (!float.IsFinite(seconds) || seconds <= SettleSeconds) throw new ArgumentOutOfRangeException(nameof(seconds));
        if (map || playingPolicy || episodeLimit != 0)
            throw new InvalidOperationException("Start manual control before running the agent.");
        manualTrial = true;
        digOnly = true;
        episodeSeconds = seconds;
    }

    public void SetManualAction(int command)
    {
        if (command < 0 || command >= ActionLabels.Length) throw new ArgumentOutOfRangeException(nameof(command));
        if (manualTrial) manualAction = command;
    }

    public void RestartManualTrial()
    {
        if (!manualTrial) return;
        manualAction = 0;
        startNextBatch = true;
    }

#if UNITY_EDITOR
    public Action<string> PpoCheckpointSaved;

    // Called by the experiment launcher before Start.
    public void ConfigureExperiment(int episodes, int policySeed, int areas, string resumeFrom, int digSeconds = 0)
    {
        if (episodes < 1) throw new ArgumentOutOfRangeException(nameof(episodes));
        if (areas < 1 || areas > MaxAreas) throw new ArgumentOutOfRangeException(nameof(areas));
        if (map || manualTrial || playingPolicy) throw new InvalidOperationException("Configure experiments before starting the agent.");
        episodeLimit = episodes;
        seed = policySeed;
        parallelAreas = areas;
        checkpoint = resumeFrom;
        digOnly = digSeconds > 0;
        if (digOnly) episodeSeconds = digSeconds;
    }

    public void ConfigurePlayback(string checkpointPath)
    {
        if (map || manualTrial || episodeLimit != 0) throw new InvalidOperationException("Configure playback before starting the agent.");
        checkpoint = checkpointPath;
        playingPolicy = true;
    }

    // Mechanism checks drive the very same action path but never update the policy.
    public Func<float[], int> DiagnosticAction;
    public event Action<bool, float> DiagnosticFinished;
#endif
    internal const int ObservationCount = 22;
    const float SettleSeconds = 2f;
    const float DefaultDigOnlyPlaybackSeconds = 30f;
    readonly float[] observation = new float[ObservationCount];
    static readonly string[] ActionLabels = { "Hold", "Boom -", "Boom +", "Arm -", "Arm +", "Bucket -", "Bucket +", "Swing -", "Swing +" };
    // Starter ranges for the reference scoop and the fixed-layout swing.
    static readonly float[] StarterMin = { -48f, 108f, -22f, -65f };
    static readonly float[] StarterMax = { -26f, 144f, 128f, 3f };
    DigFillTrainingMap map;
    DigFillPolicy policy;
    DigOnlyPpoPolicy digPolicy;
    bool digOnly;
    bool boxBaselineSet;
    double initialCut, initialFill, boxCut, boxFill;
    List<DigOnlyPpoPolicy.Step> trajectory;
    List<DigOnlyPpoPolicy.Step>[] trajectories;
    float decisionIn, warmup, holdTime, peakLoad, load;
    int action, stage;
    // Only area zero runs the coordinator. Every area owns its observations, clocks and result.
    DigFillTrainingAgent[] workers;
    int slot, activeCount, batchNumber, viewedArea;
    bool terminal, success, startNextBatch;
    float finalDug, finalDelivered;
    string checkpoint, csv;
    const string LegacyHeader = "episode,stage,goal_m3,dug_m3,peak_load_estimate_m3,delivered_m3,sim_seconds,reward";
    const string CsvHeader = LegacyHeader + ",area,batch";
    const string BoxVolumeCsvHeader = "episode,area,batch,dug_m3,box_cut_m3,box_fill_m3,peak_load_estimate_m3,sim_seconds,reward,end_reason";
    const string DigOnlyCsvHeader = BoxVolumeCsvHeader + ",layout_mode,layout_seed,cut_x_m,cut_z_m,fill_x_m,fill_z_m";

    void Start()
    {
        try
        {
            var sceneMap = GetComponent<DigFillTrainingMap>();
#if UNITY_EDITOR
            // Pressing Play in the randomized scene opens a single hands-on trial.
            if (sceneMap && sceneMap.RandomizeBoxLayout && episodeLimit == 0 && !playingPolicy && !manualTrial && DiagnosticAction == null)
            {
                ConfigureManualTrial(DefaultDigOnlyPlaybackSeconds);
                gameObject.AddComponent<DigFillManualControls>();
            }
#endif
            map = sceneMap;
            if (!map || !map.Soil || !map.Machine || map.Joints == null || map.Joints.Length != 4)
                throw new InvalidOperationException("The DigAndFillTraining map and all four joints are required.");
            if (manualTrial)
            {
                map.LockChassisAndSwing = true;
                workers = new[] { this };
                BeginBatch(true);
                return;
            }
            string resumeFrom = checkpoint;
            bool resuming = resumeFrom != null;
            if (playingPolicy) digOnly = DigOnlyPpoPolicy.HasCheckpointHeader(resumeFrom);
#if UNITY_EDITOR
            string settings = Path.GetFullPath(Path.Combine(Application.dataPath, "../UserSettings"));
            if (resuming && (!digOnly || playingPolicy)) SaveDirectory = Path.GetDirectoryName(resumeFrom);
            else if (digOnly && resuming) SaveDirectory = Path.Combine(settings, "DigOnlyRuns", $"{DateTime.Now:yyyyMMdd-HHmmss}_resumed_{Guid.NewGuid():N}");
            else if (digOnly) SaveDirectory = Path.Combine(settings, "DigOnlyRuns", $"{DateTime.Now:yyyyMMdd-HHmmss}_seed{seed}_{Guid.NewGuid():N}");
            else if (episodeLimit == 0) SaveDirectory = Path.Combine(settings, "DigFillTraining");
            else SaveDirectory = Path.Combine(settings, "DigFillRuns", $"{DateTime.Now:yyyyMMdd-HHmmss}_seed{seed}_{Guid.NewGuid():N}");
#else
            SaveDirectory = Path.Combine(Application.persistentDataPath, "DigFillTraining");
#endif
            if (digOnly && !playingPolicy) checkpoint = Path.Combine(SaveDirectory, "ppo-policy.bin");
            else checkpoint ??= Path.Combine(SaveDirectory, "policy.bin");
            csv = Path.Combine(SaveDirectory, "episodes.csv");
            if (digOnly)
            {
                digPolicy = resuming ? DigOnlyPpoPolicy.Load(resumeFrom, ObservationCount) : new DigOnlyPpoPolicy(ObservationCount, seed);
                if (playingPolicy)
                {
                    ReadPlaybackSettings(SaveDirectory);
                    map.LockChassisAndSwing = true;
                }
                else if (resuming)
                {
                    if (Episodes >= episodeLimit)
                        throw new ArgumentException($"Target {episodeLimit} must exceed the checkpoint's {Episodes} completed episodes.");
                    batchNumber = digPolicy.CompletedBatches;
                }
            }
            else policy = resuming || (episodeLimit == 0 && File.Exists(checkpoint))
                    ? DigFillPolicy.Load(checkpoint, ObservationCount) : new DigFillPolicy(ObservationCount, seed);
            if (playingPolicy)
            {
                workers = new[] { this };
                BeginBatch(digOnly);
                if (digOnly)
                    Debug.Log($"DIG_ONLY_PLAYBACK trained_episodes={Episodes} seconds={episodeSeconds:F0} checkpoint={checkpoint}");
                else
                    Debug.Log($"DIG_FILL_PLAYBACK trained_episodes={Episodes} successes={Successes} stage={stage+1} checkpoint={checkpoint}");
                return;
            }
            if (resuming && Episodes > episodeLimit)
                throw new ArgumentException($"Target {episodeLimit} is below the checkpoint's {Episodes} completed episodes.");
            if (ExperimentFinished) return;
            int count = Mathf.Clamp(parallelAreas, 1, MaxAreas);
            if (episodeLimit > 0) count = Mathf.Min(count, episodeLimit - Episodes);
#if UNITY_EDITOR
            if (DiagnosticAction != null) count = 1;
            else
#endif
                if (!digOnly) PrepareEpisodeLog();
            workers = new DigFillTrainingAgent[count];
            workers[0] = this;
            if (digOnly)
            {
                trajectories = new List<DigOnlyPpoPolicy.Step>[count];
                PrepareDigOnlyEpisodeLog(resumeFrom);
                File.WriteAllText(Path.Combine(SaveDirectory, "replay-settings.json"),
                    JsonUtility.ToJson(new PlaybackSettings
                    {
                        episodeSeconds = episodeSeconds,
                        decisionSeconds = decisionSeconds,
                        oneBucketM3 = oneBucketM3,
                        requestedSeed = seed,
                        trainingScene = gameObject.scene.path,
                        parallelAreas = parallelAreas,
                        startingEpisode = Episodes,
                        targetEpisodes = episodeLimit,
                        resumedFromCheckpoint = resuming,
                        sourceCheckpoint = resuming ? Path.GetFileName(resumeFrom) : ""
                    }, true));
                if (resuming) digPolicy.Save(checkpoint);
                SaveEpisodeCheckpoint();
            }
            int columns = Mathf.CeilToInt(Mathf.Sqrt(count));
            for (int i = 1; i < count; i++)
            {
                var offset = new Vector3(i % columns, 0, i / columns) * 48f;
                var sibling = map.CreateSibling(map.transform.position + offset);
                sibling.name = $"Dig-fill training area {i+1}";
                var worker = sibling.GetComponent<DigFillTrainingAgent>();
                worker.enabled = false;
                worker.map = sibling;
                worker.policy = policy;
                worker.digOnly = digOnly;
                worker.digPolicy = digPolicy;
                worker.slot = i;
                worker.oneBucketM3 = oneBucketM3;
                worker.episodeSeconds = episodeSeconds;
                worker.decisionSeconds = decisionSeconds;
                worker.successesPerStage = successesPerStage;
                workers[i] = worker;
            }
            if (digOnly)
                for (int i = 0; i < workers.Length; i++)
                {
                    workers[i].map.LockChassisAndSwing = true;
                    workers[i].trajectory = trajectories[i] = new List<DigOnlyPpoPolicy.Step>();
                }
            BeginBatch(digOnly);
            if (resuming)
                Debug.Log($"DIG_FILL_RESUME from={Episodes} episodes={episodeLimit} successes={Successes} areas={count} output={SaveDirectory}");
            else if (episodeLimit > 0)
                Debug.Log($"DIG_FILL_NEW episodes={episodeLimit} seed={seed} areas={count} output={SaveDirectory}");
        }
        catch (Exception e) { StopWithError(e); }
    }

    static string GetDigOnlyHistoryPath(string directory)
    {
        if (string.Equals(Path.GetFileName(directory), "checkpoints", StringComparison.OrdinalIgnoreCase))
            directory = Path.GetDirectoryName(directory);
        return Path.Combine(directory, "episodes.csv");
    }

    [Serializable]
    sealed class PlaybackSettings
    {
        public float episodeSeconds, decisionSeconds, oneBucketM3;
        public int requestedSeed, parallelAreas, startingEpisode, targetEpisodes;
        public bool resumedFromCheckpoint;
        public string sourceCheckpoint, trainingScene;
    }

    static PlaybackSettings LoadPlaybackSettings(string directory)
    {
        string run = Path.GetDirectoryName(GetDigOnlyHistoryPath(directory));
        string path = Path.Combine(run, "replay-settings.json");
        if (!File.Exists(path)) return null;
        var settings = JsonUtility.FromJson<PlaybackSettings>(File.ReadAllText(path));
        if (settings == null || !float.IsFinite(settings.episodeSeconds) || settings.episodeSeconds <= SettleSeconds ||
            !float.IsFinite(settings.decisionSeconds) || settings.decisionSeconds <= 0 ||
            !float.IsFinite(settings.oneBucketM3) || settings.oneBucketM3 <= 0)
            throw new InvalidDataException("Invalid replay-settings.json beside the archived PPO policy.");
        return settings;
    }

    public static string GetCheckpointTrainingScene(string checkpointPath) =>
        LoadPlaybackSettings(Path.GetDirectoryName(Path.GetFullPath(checkpointPath)))?.trainingScene;

    void ReadPlaybackSettings(string directory)
    {
        var settings = LoadPlaybackSettings(directory);
        if (settings == null)
        {
            episodeSeconds = ReadDigOnlyPlaybackSeconds(directory);
            return;
        }
        seed = settings.requestedSeed;
        episodeSeconds = settings.episodeSeconds;
        decisionSeconds = settings.decisionSeconds;
        oneBucketM3 = settings.oneBucketM3;
    }

    static float ReadDigOnlyPlaybackSeconds(string directory)
    {
        // Older checkpoints carry the weights and training state, but no episode duration.
        string path = GetDigOnlyHistoryPath(directory);
        if (File.Exists(path))
        {
            using var reader = File.OpenText(path);
            string[] header = reader.ReadLine()?.Split(',');
            string[] row = reader.ReadLine()?.Split(',');
            int column = header == null ? -1 : Array.IndexOf(header, "sim_seconds");
            if (column >= 0 && row != null && column < row.Length &&
                float.TryParse(row[column], NumberStyles.Float, CultureInfo.InvariantCulture, out float elapsed))
            {
                float seconds = Mathf.Round(elapsed);
                if (seconds >= 5f && seconds <= 3600f) return seconds;
            }
        }
        return DefaultDigOnlyPlaybackSeconds;
    }

    void PrepareDigOnlyEpisodeLog(string resumeFrom)
    {
        Directory.CreateDirectory(SaveDirectory);
        using var writer = new StreamWriter(csv) { NewLine = "\n" };
        writer.WriteLine(DigOnlyCsvHeader);
        if (resumeFrom == null) return;

        string path = GetDigOnlyHistoryPath(Path.GetDirectoryName(resumeFrom));
        if (!File.Exists(path)) return;
        using var reader = new StreamReader(File.Open(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete));
        string header = reader.ReadLine();
        bool hasLayout = header == DigOnlyCsvHeader;
        if (!hasLayout && header != BoxVolumeCsvHeader)
        {
            Debug.Log("Starting a new box-volume reward history. The source CSV uses a different scoring format.");
            return;
        }

        // A failed rolling save may leave episode rows ahead of the selected policy.
        string line;
        while ((line = reader.ReadLine()) != null)
        {
            int separator = line.IndexOf(',');
            if (separator < 0 || !int.TryParse(line.Substring(0, separator), NumberStyles.Integer,
                CultureInfo.InvariantCulture, out int episode) || episode > Episodes)
                break;
            if (line.Split(',').Length != (hasLayout ? 16 : 10)) break;
            // Older runs did not record the actual layout; preserve their measured rewards.
            writer.WriteLine(hasLayout ? line : line + ",,,,,,");
        }
    }

    void BeginBatch(bool reset)
    {
        startNextBatch = false;
        activeCount = episodeLimit == 0 ? workers.Length : Mathf.Min(workers.Length, episodeLimit - Episodes);
        if (digOnly)
            activeCount = Mathf.Min(activeCount, DigOnlyCheckpointInterval - Episodes % DigOnlyCheckpointInterval);
        if (viewedArea >= activeCount) ViewArea(0);
        for (int i = 0; i < workers.Length; i++)
        {
            var worker = workers[i];
            if (i >= activeCount)
            {
                worker.map.gameObject.SetActive(false);
                continue;
            }
            if (!worker.map.gameObject.activeSelf)
                worker.map.gameObject.SetActive(true);
            if (reset || worker.map.RandomizeBoxLayout)
            {
                // Number training layouts globally across parallel workers and checkpoint resumes.
                // Playback starts on the next training layout and advances on each retry.
                long episode = (long)Episodes + i + 1 + (manualTrial || playingPolicy ? batchNumber : 0);
                worker.layoutSeed = (int)(((uint)seed + 2654435761L * episode) % int.MaxValue) + 1;
                worker.map.ResetTrialLayout(worker.layoutSeed);
                if (worker.map.RandomizeBoxLayout && (manualTrial || playingPolicy))
                    Debug.Log($"DIG_FILL_LAYOUT episode={episode} seed={worker.layoutSeed} A={worker.map.DigZone.center - worker.map.transform.position} B={worker.map.FillZone.center - worker.map.transform.position}");
                worker.map.ResetMachine();
            }
            worker.BeginTrial();
        }
        batchNumber++;
        if (playingPolicy) return;
#if UNITY_EDITOR
        if (DiagnosticAction != null) return;
#endif
        if (!digOnly) policy.BeginBatch(activeCount);
    }

    void BeginTrial()
    {
        if (!(oneBucketM3 > 0 && episodeSeconds > SettleSeconds && decisionSeconds > 0 && successesPerStage > 0))
            throw new InvalidOperationException("Invalid DigFill goal, timeout, decision period or curriculum.");
        stage = Mathf.Min(2, Successes / successesPerStage);
        if (digOnly)
        {
            // The starter limits cover the reference scoop and reduce exploration outside A.
            stage = 0;
            boxBaselineSet = false;
            boxCut = boxFill = 0;
            trajectory?.Clear();
        }
#if UNITY_EDITOR
        if (DiagnosticAction != null) stage = 2;
#endif
        float grain = map.Soil.TrainingParticleVolume;
        GoalVolume = digOnly ? oneBucketM3 : stage == 0 ? Mathf.Min(oneBucketM3, grain) :
            stage == 1 ? Mathf.Min(oneBucketM3, Mathf.Max(grain, oneBucketM3 * 0.5f)) : oneBucketM3;
        Elapsed = decisionIn = holdTime = peakLoad = load = 0f;
        action = manualAction = 0;
        warmup = SettleSeconds;
        terminal = false;
    }

    void FixedUpdate()
    {
        if (workers == null || Error != null || ExperimentFinished || ((playingPolicy || manualTrial) && terminal && !startNextBatch)) return;
        try
        {
            if (startNextBatch) { BeginBatch(true); return; }
            bool reportDecisions = digOnly && episodeLimit > 0 && Application.isBatchMode;
            int previousDecisions = reportDecisions ? trajectory.Count : 0;
            bool allFinished = true;
            for (int i = 0; i < activeCount; i++)
            {
                var worker = workers[i];
                if (!worker.terminal) worker.TickArea(Time.fixedDeltaTime);
                allFinished &= worker.terminal;
            }
            // All active PPO areas decide together. One line reports the whole group once per decision.
            if (reportDecisions && trajectory.Count > previousDecisions)
            {
                string progress = FormattableString.Invariant(
                    $"DIG_ONLY_STEP episodes={Episodes + 1}-{Episodes + activeCount}/{episodeLimit} step={trajectory.Count} sim={Elapsed:F2}/{episodeSeconds:F2}");
                Debug.LogFormat(LogType.Log, LogOption.NoStacktrace, this, "{0}", progress);
            }
            if (allFinished) CompleteBatch();
        }
        catch (Exception e) { StopWithError(e); }
    }

    void TickArea(float dt)
    {
        if (warmup > 0) { warmup -= dt; return; }
        Elapsed += dt;
        if (digOnly && Elapsed + 0.0005f >= episodeSeconds)
        {
            SampleBoxVolumes();
            peakLoad = Mathf.Max(peakLoad, map.Soil.TrainingBucketLoad(map.BucketLoadBounds));
            terminal = true;
            finalDug = map.Soil.TrainingDugCount * map.Soil.TrainingParticleVolume;
            return;
        }
        if (decisionIn <= 0.0001f)
        {
            load = map.Soil.TrainingBucketLoad(map.BucketLoadBounds);
            peakLoad = Mathf.Max(peakLoad, load);
            if (digOnly) SampleBoxVolumes();
            if (!manualTrial)
            {
                action = ChoosePolicyAction();
                if (action < 0 || action >= DigFillPolicy.ActionCount) throw new ArgumentOutOfRangeException(nameof(action));
            }
            decisionIn = decisionSeconds;
        }
        decisionIn -= dt;
        if (manualTrial) action = manualAction;
        ApplyAction(dt);
        if (digOnly) return;
        Vector3 tip = map.Tip.position;
        Bounds fill = map.FillZone;
        bool withdrawn = Mathf.Abs(tip.x - fill.center.x) > fill.extents.x + 0.25f ||
                         Mathf.Abs(tip.z - fill.center.z) > fill.extents.z + 0.25f;
        holdTime = map.Soil.TrainingDepositedVolume + 0.000001f >= GoalVolume && withdrawn ? holdTime + dt : 0f;
        if (holdTime >= SettleSeconds || Elapsed >= episodeSeconds)
        {
            terminal = true;
            success = holdTime >= SettleSeconds;
            finalDelivered = map.Soil.TrainingDepositedVolume;
            finalDug = map.Soil.TrainingDugCount * map.Soil.TrainingParticleVolume;
        }
    }

    int ChoosePolicyAction()
    {
        Observe();
        if (digOnly)
        {
            if (playingPolicy) return digPolicy.SampleForPlayback(observation);
            var step = digPolicy.Decide(observation);
            trajectory.Add(step);
            return step.Action;
        }
#if UNITY_EDITOR
        if (DiagnosticAction != null) return DiagnosticAction(observation);
#endif
        return playingPolicy ? policy.SampleForPlayback(observation) : policy.Sample(slot, observation);
    }

    void SampleBoxVolumes()
    {
        double cut = map.Soil.TerrainCutVolume;
        double fill = map.Soil.TerrainFillVolume;
        if (!boxBaselineSet)
        {
            // The excavator has settled. Start scoring from its first controllable state.
            initialCut = cut;
            initialFill = fill;
            boxBaselineSet = true;
        }
        double previous = boxCut + boxFill;
        boxCut = cut - initialCut;
        boxFill = fill - initialFill;
        if (trajectory != null && trajectory.Count > 0)
            trajectory[trajectory.Count - 1].Reward = (float)((boxCut + boxFill - previous) / oneBucketM3);
    }

    void ApplyAction(float dt)
    {
        if (action == 0) return;
        int index = (action - 1) / 2;
        var joint = map.Joints[index];
        var drive = joint.xDrive;
        int direction = (action % 2 == 0) ? 1 : -1;
        bool free = joint.twistLock == ArticulationDofLock.FreeMotion;
        float low = free ? -180f : drive.lowerLimit;
        float high = free ? 180f : drive.upperLimit;
        if (stage < 2 && !(index == 3 && map.RandomizeBoxLayout))
        {
            float expansion = stage == 0 ? 0f : 0.25f;
            low = Mathf.Max(low, Mathf.Lerp(StarterMin[index], low, expansion));
            high = Mathf.Min(high, Mathf.Lerp(StarterMax[index], high, expansion));
        }
        drive.target = Mathf.Clamp(drive.target + direction * (index == 3 ? 20f : 32f) * dt, low, high);
        joint.xDrive = drive;
    }

    void Observe()
    {
        float fill = digOnly ? NormalizeVolume(boxFill, oneBucketM3)
            : Mathf.Clamp01(map.Soil.TrainingDepositedVolume / GoalVolume);
        float cut = digOnly ? NormalizeVolume(boxCut, oneBucketM3) : GoalVolume / oneBucketM3;
        WriteObservations(map, observation, 0, load / oneBucketM3, fill, cut, 1f - Elapsed / episodeSeconds);
    }

    internal static float NormalizeVolume(double volume, float bucketM3) =>
        (float)(volume / (bucketM3 + Math.Abs(volume)));

    internal static void WriteObservations(DigFillTrainingMap map, float[] observation, int offset,
        float loadRatio, float fill, float cut, float remaining)
    {
        int i = offset;
        // 한 관절당 세 칸씩 쓴다. 붐 [0..2], 암 [3..5], 버킷 [6..8], 스윙 [9..11] 순서다.
        foreach (var joint in map.Joints)
        {
            // [0, 3, 6, 9] 실제 각도. 물리 엔진이 측정한 각도를 도 단위로 바꿔 180°로 나눈다.
            observation[i++] = Mathf.DeltaAngle(0, joint.jointPosition[0] * Mathf.Rad2Deg) / 180f;
            // [1, 4, 7, 10] 실제 각속도. 3 rad/s로 나누고 -1~1로 제한한다.
            observation[i++] = Mathf.Clamp(joint.jointVelocity[0] / 3f, -1f, 1f);
            // [2, 5, 8, 11] 드라이브에 명령한 목표 각도 / 180°. 지면을 누를 때는 실제 각도와 다를 수 있다.
            observation[i++] = Mathf.Clamp(joint.xDrive.target / 180f, -1f, 1f);
        }
        WriteTipOffset(map, map.DigZone, observation, ref i);
        WriteTipOffset(map, map.FillZone, observation, ref i);
        observation[i++] = Mathf.Clamp01(loadRatio);
        // Dig-only은 B 순성토와 A 순절토, 운반 모드는 운반 진행률과 목표량을 사용한다.
        observation[i++] = fill;
        observation[i++] = cut;
        observation[i] = Mathf.Clamp01(remaining);
    }

    static void WriteTipOffset(DigFillTrainingMap map, Bounds zone, float[] observation, ref int i)
    {
        // 박스 중심에서 버킷 끝 좌표를 빼고 차체 기준 방향으로 바꾼다. 8 m로 나누므로 앞쪽 4 m는 Z = +0.5다.
        Vector3 delta = map.Machine.InverseTransformDirection(zone.center - map.Tip.position) / 8f;
        observation[i++] = delta.x;  // A[12] 또는 B[15]. 차체 오른쪽이 +
        observation[i++] = delta.y;  // A[13] 또는 B[16]. 차체 위쪽이 +
        observation[i++] = delta.z;  // A[14] 또는 B[17]. 차체 앞쪽이 +
    }

    void CompleteBatch()
    {
        if (manualTrial) return;
        if (playingPolicy)
        {
            if (digOnly)
                Debug.Log($"DIG_ONLY_PLAYBACK_RESULT attempt={batchNumber} box_cut={boxCut*1000:F1}L box_fill={boxFill*1000:F1}L reward={(boxCut + boxFill)/oneBucketM3:F3} seconds={Elapsed:F1}");
            else
                Debug.Log($"DIG_FILL_PLAYBACK_RESULT attempt={batchNumber} stage={stage+1} reward={(success ? 1 : 0)} delivered={finalDelivered:F5} goal={GoalVolume:F5}");
            return;
        }
        startNextBatch = true;
        if (digOnly)
        {
            CompleteDigBatch();
            return;
        }
#if UNITY_EDITOR
        if (DiagnosticAction != null)
        {
            DiagnosticFinished?.Invoke(success, finalDelivered);
            return;
        }
#endif
        int firstEpisode = Episodes + 1;
        var rewards = new float[activeCount];
        var rows = new StringBuilder();
        for (int i = 0; i < activeCount; i++)
        {
            var worker = workers[i];
            rewards[i] = worker.success ? 1 : 0;
            rows.AppendFormat(CultureInfo.InvariantCulture,
                "{0},{1},{2:F5},{3:F5},{4:F5},{5:F5},{6:F2},{7},{8},{9}\n", firstEpisode + i,
                worker.stage + 1, worker.GoalVolume, worker.finalDug, worker.peakLoad, worker.finalDelivered,
                worker.Elapsed, rewards[i], i + 1, batchNumber);
        }
        policy.FinishBatch(rewards);
        // The atomic checkpoint is the commit marker. Resume removes any rows beyond it.
        File.AppendAllText(csv, rows.ToString());
        policy.Save(checkpoint);
        for (int i = 0; i < activeCount; i++)
        {
            var worker = workers[i];
            Debug.Log($"DIG_FILL episode={firstEpisode+i} stage={worker.stage+1} reward={rewards[i]} delivered={worker.finalDelivered:F5} goal={worker.GoalVolume:F5} area={i+1} batch={batchNumber}");
        }
    }

    void CompleteDigBatch()
    {
        int firstEpisode = Episodes + 1;
        digPolicy.Train(trajectories, activeCount);
        var rows = new StringBuilder();
        for (int i = 0; i < activeCount; i++)
        {
            var worker = workers[i];
            float reward = 0;
            foreach (var step in worker.trajectory) reward += step.Reward;
            rows.AppendFormat(CultureInfo.InvariantCulture, "{0},{1},{2},{3:F6},{4:F6},{5:F6},{6:F6},{7:F3},{8:F6},timeout",
                firstEpisode + i, i + 1, batchNumber, worker.finalDug, worker.boxCut, worker.boxFill, worker.peakLoad, worker.Elapsed, reward);
            var area = worker.map;
            Vector3 cut = area.DigZone.center - area.transform.position, fill = area.FillZone.center - area.transform.position;
            rows.AppendFormat(CultureInfo.InvariantCulture, ",{0},{1},{2:F4},{3:F4},{4:F4},{5:F4}\n",
                area.RandomizeBoxLayout ? "random" : "fixed", area.RandomizeBoxLayout ? worker.layoutSeed.ToString(CultureInfo.InvariantCulture) : "",
                cut.x, cut.z, fill.x, fill.z);
            Debug.Log($"DIG_ONLY episode={firstEpisode+i}/{episodeLimit} box_cut={worker.boxCut*1000:F1}L box_fill={worker.boxFill*1000:F1}L reward={reward:F3} area={i+1} timeout={worker.Elapsed:F1}s");
        }
        File.AppendAllText(csv, rows.ToString());
        digPolicy.Save(checkpoint);
        if (Episodes % DigOnlyCheckpointInterval == 0 || ExperimentFinished) SaveEpisodeCheckpoint();
    }

    void SaveEpisodeCheckpoint()
    {
        string directory = Path.Combine(SaveDirectory, "checkpoints");
        Directory.CreateDirectory(directory);
        string snapshot = Path.Combine(directory, $"ppo-policy-{Episodes:D6}.bin");
        digPolicy.Save(snapshot);
        Debug.Log($"DIG_ONLY_CHECKPOINT episode={Episodes} path={snapshot}");
#if UNITY_EDITOR
        PpoCheckpointSaved?.Invoke(snapshot);
#endif
    }

    void PrepareEpisodeLog()
    {
        Directory.CreateDirectory(SaveDirectory);
        if (!File.Exists(csv))
        {
            File.WriteAllText(csv, CsvHeader + "\n");
            return;
        }
        string[] lines = File.ReadAllLines(csv);
        bool legacy = lines.Length > 0 && lines[0] == LegacyHeader;
        if (lines.Length > 0 && !legacy && lines[0] != CsvHeader)
            throw new InvalidDataException("Unrecognized dig-and-fill episode log header.");
        var committed = new List<string> { CsvHeader };
        for (int i = 1; i < lines.Length; i++)
        {
            string[] fields = lines[i].Split(',');
            if (!int.TryParse(fields[0], out int episode) || episode > Episodes) break;
            if (fields.Length != (legacy ? 8 : 10))
                throw new InvalidDataException($"Incomplete dig-and-fill episode log at episode {episode}.");
            batchNumber = legacy ? episode : int.Parse(fields[9], CultureInfo.InvariantCulture);
            committed.Add(legacy ? $"{lines[i]},1,{episode}" : lines[i]);
        }
        if (!legacy && committed.Count == lines.Length) return;
        string temp = csv + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            File.WriteAllLines(temp, committed);
            File.Replace(temp, csv, null);
        }
        finally { if (File.Exists(temp)) File.Delete(temp); }
    }

    void StopWithError(Exception error)
    {
        Error = error.Message;
        Debug.LogException(error, this);
    }

    void ViewArea(int next)
    {
        var camera = Camera.main;
        if (camera) camera.transform.position += workers[next].map.transform.position - workers[viewedArea].map.transform.position;
        viewedArea = next;
    }

    void OnGUI()
    {
        if (Application.isBatchMode) return;
        if (digOnly)
        {
            GUILayout.BeginArea(new Rect(12, 12, 390, 150), GUI.skin.box);
            string heading = manualTrial ? "Manual control" : playingPolicy ? "Saved policy playback" : $"Completed {Episodes}/{episodeLimit}";
            GUILayout.Label("ZX120 | Cut and fill PPO | " + heading);
            if (Error != null) GUILayout.Label(Error);
            else
            {
                if (playingPolicy) GUILayout.Label($"Trained for {Episodes} episodes | Attempt {batchNumber}");
                if (manualTrial)
                    GUILayout.Label(terminal ? "Trial complete" : warmup > 0 ? "Settling..." : $"Action: {ActionLabels[action]}");
                if (map && map.RandomizeBoxLayout) GUILayout.Label($"Random layout seed: {layoutSeed}");
                GUILayout.Label($"A net cut {boxCut*1000:F1} L  |  B net fill {boxFill*1000:F1} L");
                GUILayout.Label($"Reward {(boxCut + boxFill)/oneBucketM3:F3}  |  {Elapsed:F1}/{episodeSeconds:F0} s");
                if (playingPolicy && terminal && GUILayout.Button("Try again")) startNextBatch = true;
            }
            GUILayout.EndArea();
            return;
        }
        GUILayout.BeginArea(new Rect(12, 12, 390, 170), GUI.skin.box);
        string mode = "Monte Carlo";
#if UNITY_EDITOR
        if (DiagnosticAction != null) mode = "Reference scoop";
#endif
        if (playingPolicy) mode = "Saved policy playback";
        GUILayout.Label("ZX120   |   Dig and fill   |   " + mode);
        if (Error != null) GUILayout.Label(Error);
        else if (workers != null && activeCount > 0)
        {
            var worker = workers[viewedArea];
            string limit = episodeLimit > 0 ? "/" + episodeLimit : "";
            GUILayout.Label(playingPolicy
                ? $"Trained for {Episodes} episodes   |   Attempt {batchNumber}"
                : $"Completed {Episodes}{limit}   |   Successes {Successes}   |   Batch {batchNumber}");
            GUILayout.Label($"Area {viewedArea+1}/{activeCount}   |   Stage {worker.stage+1}/3   |   {worker.Elapsed:F0} / {episodeSeconds:F0} s");
            float deposited = worker.terminal ? worker.finalDelivered : worker.map.Soil.TrainingDepositedVolume;
            string status = worker.terminal ? (worker.success ? "Success (+1)" : "Timeout (0)") : ActionLabels[worker.action];
            GUILayout.Label($"Deposited {deposited*1000:F1} / {worker.GoalVolume*1000:F1} L   |   {status}");
            if (activeCount > 1 && GUILayout.Button("View next area")) ViewArea((viewedArea+1) % activeCount);
            if (playingPolicy && terminal && GUILayout.Button("Try again")) startNextBatch = true;
        }
        GUILayout.EndArea();
    }
}
