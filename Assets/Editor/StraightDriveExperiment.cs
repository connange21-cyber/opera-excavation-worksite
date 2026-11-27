using System;
using System.Globalization;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public sealed class StraightDriveExperiment : EditorWindow
{
    const string Key = "OperaSim.StraightDrive.";
    [SerializeField] int episodes = 128, areas = 4, seed = 42;
    [SerializeField] float seconds = 15f;

    [MenuItem("Tools/OperaSim/Train straight drive PPO")]
    static void Open() => GetWindow<StraightDriveExperiment>("Straight Drive PPO");

    [MenuItem("Tools/OperaSim/Play trained straight drive PPO")]
    static void Play()
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode) return;
        string path = EditorUtility.OpenFilePanel("Select drive-policy.bin", "UserSettings/DriveRuns", "bin");
        if (!string.IsNullOrEmpty(path) && EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())
            Launch(2, 1, 101, 15f, path, StraightDriveTraining.RunMode.Evaluate);
    }

    void OnGUI()
    {
        episodes = EditorGUILayout.IntField("Episodes", episodes);
        areas = EditorGUILayout.IntSlider("Parallel areas", areas, 1, StraightDriveTraining.MaxAreas);
        seed = EditorGUILayout.IntField("Seed", seed);
        seconds = EditorGUILayout.FloatField("Seconds per episode", seconds);
        using (new EditorGUI.DisabledScope(episodes < 1 || seconds < 5 || EditorApplication.isPlayingOrWillChangePlaymode))
            if (GUILayout.Button("Train from scratch") && EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())
                Launch(episodes, areas, seed, seconds, "", StraightDriveTraining.RunMode.Train);
    }

    public static void StartBatch()
    {
        try
        {
            string[] args = Environment.GetCommandLineArgs();
            bool check = Array.IndexOf(args, "-driveCheck") >= 0;
            bool evaluate = Array.IndexOf(args, "-driveEvaluate") >= 0;
            var mode = check ? StraightDriveTraining.RunMode.CheckControls
                : evaluate ? StraightDriveTraining.RunMode.Evaluate : StraightDriveTraining.RunMode.Train;
            int count = check ? 2 : int.Parse(Read(args, "-digFillEpisodes", "128"), CultureInfo.InvariantCulture);
            int areas = check ? 2 : int.Parse(Read(args, "-digFillAreas", "4"), CultureInfo.InvariantCulture);
            int seed = int.Parse(Read(args, "-digFillSeed", "42"), CultureInfo.InvariantCulture);
            float seconds = float.Parse(Read(args, "-driveSeconds", "15"), CultureInfo.InvariantCulture);
            string checkpoint = Read(args, "-digFillResumeFrom", "");
            if (evaluate && string.IsNullOrEmpty(checkpoint)) throw new ArgumentException("Evaluation requires drive-policy.bin.");
            Launch(count, areas, seed, seconds, checkpoint, mode);
        }
        catch (Exception error) { Debug.LogException(error); EditorApplication.Exit(1); }
    }

    static string Read(string[] args, string key, string fallback)
    {
        int i = Array.IndexOf(args, key);
        if (i < 0) return fallback;
        if (i + 1 == args.Length) throw new ArgumentException($"Missing value for {key}.");
        return args[i + 1];
    }

    static void Launch(int count, int areas, int seed, float seconds, string checkpoint, StraightDriveTraining.RunMode mode)
    {
        EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);
        SessionState.SetInt(Key + "Episodes", count);
        SessionState.SetInt(Key + "Areas", areas);
        SessionState.SetInt(Key + "Seed", seed);
        SessionState.SetFloat(Key + "Seconds", seconds);
        SessionState.SetString(Key + "Checkpoint", checkpoint);
        SessionState.SetInt(Key + "Mode", (int)mode);
        EditorApplication.isPlaying = true;
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void Begin()
    {
        int count = SessionState.GetInt(Key + "Episodes", 0);
        if (count == 0) return;
        SessionState.EraseInt(Key + "Episodes");
        try
        {
            var mode = (StraightDriveTraining.RunMode)SessionState.GetInt(Key + "Mode", 0);
            var trainer = new GameObject("Straight Drive PPO").AddComponent<StraightDriveTraining>();
            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>("Assets/Prefab/zx120.prefab");
            string checkpoint = SessionState.GetString(Key + "Checkpoint", "");
            trainer.Configure(prefab, count, SessionState.GetInt(Key + "Areas", 4), SessionState.GetInt(Key + "Seed", 42),
                SessionState.GetFloat(Key + "Seconds", 15f), string.IsNullOrEmpty(checkpoint) ? null : checkpoint, mode);
            if (Application.isBatchMode)
            {
                Time.timeScale = 48f;
                Time.maximumDeltaTime = 1f;
            }

            double start = EditorApplication.timeSinceStartup;
            EditorApplication.update += Watch;

            void Watch()
            {
                if (trainer && EditorApplication.isPlaying && !trainer.Finished && trainer.Error == null) return;
                EditorApplication.update -= Watch;
                if (!EditorApplication.isPlaying && !Application.isBatchMode) return;
                bool ok = trainer && trainer.Finished && (mode != StraightDriveTraining.RunMode.CheckControls || trainer.Successes == 2);
                if (ok)
                    Debug.Log($"Completed straight drive {mode} in {EditorApplication.timeSinceStartup - start:F1} s: " +
                              $"forward successes {trainer.ForwardSuccesses}, reverse successes {trainer.ReverseSuccesses}. {trainer.SaveDirectory}");
                else Debug.LogError(trainer ? trainer.Error ?? "Straight drive did not pass the check." : "Straight drive stopped.");
                Finish(ok, mode);
            }
        }
        catch (Exception error)
        {
            Debug.LogException(error);
            Finish(false, StraightDriveTraining.RunMode.Train);
        }
    }

    static void Finish(bool ok, StraightDriveTraining.RunMode mode)
    {
        if (Application.isBatchMode) EditorApplication.Exit(ok ? 0 : 1);
        else if (!ok || mode != StraightDriveTraining.RunMode.Evaluate) EditorApplication.isPlaying = false;
    }
}
