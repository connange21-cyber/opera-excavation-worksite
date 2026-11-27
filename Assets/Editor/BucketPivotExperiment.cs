using System;
using System.Globalization;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public sealed class BucketPivotExperiment : EditorWindow
{
    const string Key = "OperaSim.BucketPivot.";
    const float DefaultSeconds = 35f;
    [SerializeField] int episodes = 100, areas = 4, seed = 42;
    [SerializeField] float seconds = DefaultSeconds;

    [MenuItem("Tools/OperaSim/Train bucket pivot PPO")]
    static void Open() => GetWindow<BucketPivotExperiment>("Bucket Pivot PPO");

    [MenuItem("Tools/OperaSim/Play trained bucket pivot PPO")]
    static void Play()
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode) return;
        string checkpoint = SelectPolicy();
        if (!string.IsNullOrEmpty(checkpoint))
            Launch(20, 1, 101, DefaultSeconds, checkpoint, BucketPivotTraining.RunMode.Evaluate);
    }

    static string SelectPolicy()
    {
        string directory = Path.Combine(Application.dataPath, "..", "UserSettings", "PivotRuns");
        return EditorUtility.OpenFilePanel("Select pivot-policy.bin",
            Directory.Exists(directory) ? Path.GetFullPath(directory) : Application.dataPath, "bin");
    }

    void OnGUI()
    {
        episodes = EditorGUILayout.IntField("Total target episodes", episodes);
        areas = EditorGUILayout.IntSlider("Parallel areas", areas, 1, BucketPivotTraining.MaxAreas);
        seed = EditorGUILayout.IntField("Seed", seed);
        seconds = EditorGUILayout.FloatField("Seconds per episode", seconds);
        using (new EditorGUI.DisabledScope(EditorApplication.isPlayingOrWillChangePlaymode))
        {
            if (GUILayout.Button("Check left / right turns"))
                Launch(BucketPivotTraining.CheckEpisodes, 1, seed, DefaultSeconds, null, BucketPivotTraining.RunMode.CheckControls);
            using (new EditorGUI.DisabledScope(episodes < 1 || !float.IsFinite(seconds) || seconds < 5))
            {
                if (GUILayout.Button("Train from scratch"))
                    Launch(episodes, areas, seed, seconds, null, BucketPivotTraining.RunMode.Train);
                if (GUILayout.Button("Resume from checkpoint"))
                {
                    string checkpoint = SelectPolicy();
                    if (!string.IsNullOrEmpty(checkpoint))
                        Launch(episodes, areas, seed, seconds, checkpoint, BucketPivotTraining.RunMode.Train);
                }
            }
        }
    }

    public static void StartBatch()
    {
        try
        {
            string[] args = Environment.GetCommandLineArgs();
            bool check = Array.IndexOf(args, "-pivotCheck") >= 0;
            bool evaluate = Array.IndexOf(args, "-pivotEvaluate") >= 0;
            if (check && evaluate) throw new ArgumentException("Specify one run mode.");
            var mode = check ? BucketPivotTraining.RunMode.CheckControls
                : evaluate ? BucketPivotTraining.RunMode.Evaluate : BucketPivotTraining.RunMode.Train;
            int count = check ? BucketPivotTraining.CheckEpisodes : int.Parse(Read("-pivotEpisodes", "100"), CultureInfo.InvariantCulture);
            int areas = check ? 2 : int.Parse(Read("-pivotAreas", "4"), CultureInfo.InvariantCulture);
            int seed = int.Parse(Read("-pivotSeed", "42"), CultureInfo.InvariantCulture);
            float seconds = check ? DefaultSeconds : float.Parse(Read("-pivotSeconds", "35"), CultureInfo.InvariantCulture);
            string checkpoint = Read("-pivotCheckpoint", "");
            if (evaluate && string.IsNullOrEmpty(checkpoint)) throw new ArgumentException("Evaluation requires a pivot checkpoint.");
            if (count < 1 || areas < 1 || areas > BucketPivotTraining.MaxAreas || !float.IsFinite(seconds) || seconds < 5f)
                throw new ArgumentOutOfRangeException("Invalid episode count, area count or duration.");
            Launch(count, areas, seed, seconds, checkpoint, mode);

            string Read(string key, string fallback)
            {
                int i = Array.IndexOf(args, key);
                if (i < 0) return fallback;
                if (i + 1 >= args.Length) throw new ArgumentException("Missing value for " + key);
                return args[i + 1];
            }
        }
        catch (Exception error)
        {
            Debug.LogException(error);
            EditorApplication.Exit(1);
        }
    }

    static void Launch(int count, int parallel, int policySeed, float duration, string checkpoint, BucketPivotTraining.RunMode mode)
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode) return;
        if (!Application.isBatchMode && !EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);
        SessionState.SetInt(Key + "Episodes", count);
        SessionState.SetInt(Key + "Areas", parallel);
        SessionState.SetInt(Key + "Seed", policySeed);
        SessionState.SetFloat(Key + "Seconds", duration);
        SessionState.SetString(Key + "Checkpoint", checkpoint ?? "");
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
            var mode = (BucketPivotTraining.RunMode)SessionState.GetInt(Key + "Mode", 0);
            var trainer = new GameObject("Bucket Pivot PPO").AddComponent<BucketPivotTraining>();
            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>("Assets/Prefab/zx120.prefab");
            string checkpoint = SessionState.GetString(Key + "Checkpoint", "");
            trainer.Configure(prefab, count, SessionState.GetInt(Key + "Areas", 4), SessionState.GetInt(Key + "Seed", 42),
                SessionState.GetFloat(Key + "Seconds", DefaultSeconds), string.IsNullOrEmpty(checkpoint) ? null : checkpoint, mode);
            if (Application.isBatchMode)
            {
                Time.timeScale = 100f;
                Time.maximumDeltaTime = 1f;
            }
            EditorApplication.update += Watch;
            void Watch()
            {
                if (trainer && EditorApplication.isPlaying && !trainer.Finished && trainer.Error == null) return;
                EditorApplication.update -= Watch;
                if (!EditorApplication.isPlaying && !Application.isBatchMode) return;
                bool ok = trainer && trainer.Finished && trainer.Error == null
                    && (mode != BucketPivotTraining.RunMode.CheckControls || trainer.Successes == count);
                if (ok) Debug.Log($"Completed bucket pivot {mode}. Episodes {trainer.Completed}/{count}, successes {trainer.Successes}. {trainer.SaveDirectory}");
                else Debug.LogError(trainer ? trainer.Error ?? "Bucket pivot check failed." : "Bucket pivot stopped.");
                Finish(ok);
            }
        }
        catch (Exception error)
        {
            Debug.LogException(error);
            Finish(false);
        }
    }

    static void Finish(bool ok)
    {
        if (Application.isBatchMode) EditorApplication.Exit(ok ? 0 : 1);
        else EditorApplication.isPlaying = false;
    }
}
