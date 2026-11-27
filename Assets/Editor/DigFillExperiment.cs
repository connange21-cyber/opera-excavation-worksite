using System;
using System.Globalization;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public sealed class DigFillExperiment : EditorWindow
{
    const string CountKey = "OperaSim.NewDigFill.Episodes";
    const string SeedKey = "OperaSim.NewDigFill.Seed";
    const string AreasKey = "OperaSim.NewDigFill.Areas";
    const string ResumeKey = "OperaSim.NewDigFill.ResumeFrom";
    const string DigSecondsKey = "OperaSim.NewDigFill.DigSeconds";
    [SerializeField] int episodes = 100, seed = 42, areas = DigFillTrainingAgent.DefaultAreas;
    [SerializeField] bool digOnly;
    [SerializeField] bool randomizeBoxes;
    [SerializeField] int digSeconds = 30;

    [MenuItem("Tools/OperaSim/Train dig and fill from scratch")]
    static void Open()
    {
        var window = GetWindow<DigFillExperiment>("New dig and fill training");
        window.randomizeBoxes = DigFillTrainingMenu.ActiveTrainingScene == DigFillTrainingMenu.RandomizedScenePath;
        if (window.randomizeBoxes) window.digOnly = true;
    }

    void OnGUI()
    {
        episodes = EditorGUILayout.IntField("Total episodes", episodes);
        areas = EditorGUILayout.IntSlider("Parallel areas", areas, 1, DigFillTrainingAgent.MaxAreas);
        seed = EditorGUILayout.IntField("Policy seed", seed);
        digOnly = EditorGUILayout.Toggle("Cut and fill boxes (PPO)", digOnly);
        if (digOnly)
        {
            digSeconds = EditorGUILayout.IntField("Seconds per episode", digSeconds);
            randomizeBoxes = EditorGUILayout.Toggle("Randomize box positions", randomizeBoxes);
        }
        using (new EditorGUI.DisabledScope(episodes < 1 || (digOnly && digSeconds < 5) || EditorApplication.isPlayingOrWillChangePlaymode))
            if (GUILayout.Button("Train from scratch") && EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())
                Launch(episodes, seed, areas, null, digOnly ? digSeconds : 0, digOnly && randomizeBoxes);
    }

    public static void StartBatch()
    {
        if (!Application.isBatchMode) throw new InvalidOperationException("Use the training window in an interactive Editor.");
        try
        {
            string[] args = Environment.GetCommandLineArgs();
            int areas = Array.IndexOf(args, "-digFillAreas") >= 0
                ? ReadInt(args, "-digFillAreas") : DigFillTrainingAgent.DefaultAreas;
            int resumeIndex = Array.IndexOf(args, "-digFillResumeFrom");
            int seconds = Array.IndexOf(args, "-digOnlySeconds") < 0 ? 0 : ReadInt(args, "-digOnlySeconds");
            string resumeFrom = null;
            if (resumeIndex >= 0)
            {
                if (resumeIndex + 1 >= args.Length)
                    throw new ArgumentException("Expected a checkpoint path after -digFillResumeFrom.");
                resumeFrom = Path.GetFullPath(args[resumeIndex + 1]);
                if (!File.Exists(resumeFrom))
                    throw new FileNotFoundException("Training checkpoint not found.", resumeFrom);
                if (seconds > 0 && !DigOnlyPpoPolicy.HasCheckpointHeader(resumeFrom))
                    throw new InvalidDataException("Specify a Dig-only PPO checkpoint when using dig-only training.");
                if (seconds == 0 && !string.Equals(Path.GetFileName(resumeFrom), "policy.bin", StringComparison.OrdinalIgnoreCase))
                    throw new ArgumentException("Specify the dig-and-fill run's policy.bin checkpoint beside its episodes.csv.");
            }
            bool randomize = Array.IndexOf(args, "-digFillRandomizeBoxes") >= 0;
            Launch(ReadInt(args, "-digFillEpisodes"), ReadInt(args, "-digFillSeed"), areas, resumeFrom, seconds, randomize);
        }
        catch (Exception e) { Debug.LogException(e); EditorApplication.Exit(1); }
    }

    static int ReadInt(string[] args, string key)
    {
        int i = Array.IndexOf(args, key);
        if (i < 0 || i + 1 >= args.Length || !int.TryParse(args[i+1], NumberStyles.Integer, CultureInfo.InvariantCulture, out int n))
            throw new ArgumentException($"Expected an integer after {key}.");
        return n;
    }

    static void Launch(int count, int policySeed, int areas, string resumeFrom, int seconds, bool randomize)
    {
        if (count < 1) throw new ArgumentOutOfRangeException(nameof(count));
        if (seconds != 0 && seconds < 5) throw new ArgumentOutOfRangeException(nameof(seconds));
        if (randomize && seconds == 0) throw new ArgumentException("Randomized box positions require cut and fill PPO.");
        if (areas < 1 || areas > DigFillTrainingAgent.MaxAreas)
            throw new ArgumentOutOfRangeException(nameof(areas), $"Choose between 1 and {DigFillTrainingAgent.MaxAreas} training areas.");
        if (seconds > 0 && !Application.isBatchMode) AssetDatabase.SaveAssets();
        EditorSceneManager.OpenScene(randomize ? DigFillTrainingMenu.RandomizedScenePath : DigFillTrainingMenu.ScenePath);
        SessionState.SetInt(SeedKey, policySeed);
        SessionState.SetInt(CountKey, count);
        SessionState.SetInt(AreasKey, areas);
        SessionState.SetString(ResumeKey, resumeFrom ?? "");
        SessionState.SetInt(DigSecondsKey, seconds);
        EditorApplication.isPlaying = true;
    }

    // Play Mode reloads the scripting domain. Pass the request through SessionState.
    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void Begin()
    {
        int count = SessionState.GetInt(CountKey, 0);
        if (count == 0) return;
        int policySeed = SessionState.GetInt(SeedKey, 0);
        int areas = SessionState.GetInt(AreasKey, DigFillTrainingAgent.DefaultAreas);
        string resumeFrom = SessionState.GetString(ResumeKey, "");
        int seconds = SessionState.GetInt(DigSecondsKey, 0);
        SessionState.EraseInt(CountKey);
        SessionState.EraseInt(SeedKey);
        SessionState.EraseInt(AreasKey);
        SessionState.EraseString(ResumeKey);
        SessionState.EraseInt(DigSecondsKey);
        var agent = UnityEngine.Object.FindFirstObjectByType<DigFillTrainingAgent>();
        if (!agent) { Finish(false, "Training scene is missing its agent."); return; }
        agent.ConfigureExperiment(count, policySeed, areas, string.IsNullOrEmpty(resumeFrom) ? null : resumeFrom, seconds);
        DigFillReplayArchive.PpoRunArchive replay = null;
        if (seconds > 0)
        {
            replay = new DigFillReplayArchive.PpoRunArchive();
            agent.PpoCheckpointSaved += replay.OnCheckpointSaved;
        }
        if (Application.isBatchMode)
        {
            Time.timeScale = 100f;
            // Let headless frames catch up without changing the physics integration step.
            if (seconds > 0) Time.maximumDeltaTime = 1f;
        }
        double started = EditorApplication.timeSinceStartup;
        EditorApplication.update += Watch;

        void Watch()
        {
            if (agent && EditorApplication.isPlaying && !agent.ExperimentFinished && agent.Error == null) return;
            EditorApplication.update -= Watch;
            if (!EditorApplication.isPlaying && !Application.isBatchMode) return;
            bool ok = agent && agent.Error == null && agent.ExperimentFinished;
            string summary = seconds > 0
                ? $"Completed {count} cut and fill PPO episodes in {EditorApplication.timeSinceStartup-started:F1} wall seconds. Archived {replay.ArchivedCount}/{replay.checkpoints.Count} replay snapshots."
                : $"Completed {count} episodes; {agent?.Successes} successful.";
            Finish(ok, ok ? $"{summary} Output: {agent.SaveDirectory}"
                         : (agent ? agent.Error : null) ?? "Training stopped before completing the requested episodes.");
        }
    }

    static void Finish(bool ok, string message)
    {
        if (ok) Debug.Log(message); else Debug.LogError(message);
        if (Application.isBatchMode) EditorApplication.Exit(ok ? 0 : 1);
        else EditorApplication.isPlaying = false;
    }
}
