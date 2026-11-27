using System;
using System.Globalization;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

public sealed class GroundNavigationExperiment : EditorWindow
{
    const string ScenePath = "Assets/Scenes/GroundNavigationFlat.unity";
    const string Key = "OperaSim.GroundNavigation.";
    const int MaxAreas = StraightDriveTraining.MaxAreas;
    [SerializeField] int episodes = 100, areas = 4, seed = 42;
    [SerializeField] float seconds = 60f;

    [MenuItem("Tools/OperaSim/Ground navigation PPO")]
    static void OpenWindow() => GetWindow<GroundNavigationExperiment>("Ground navigation PPO");

    void OnGUI()
    {
        using (new EditorGUI.DisabledScope(EditorApplication.isPlayingOrWillChangePlaymode))
        {
            if (GUILayout.Button("Open flat training map")) OpenMap();
            episodes = EditorGUILayout.IntField("Total target episodes", episodes);
            areas = EditorGUILayout.IntSlider("Parallel areas", areas, 1, MaxAreas);
            seed = EditorGUILayout.IntField("Seed", seed);
            seconds = EditorGUILayout.FloatField("Seconds per episode", seconds);
            using (new EditorGUI.DisabledScope(episodes < 1 || !float.IsFinite(seconds) || seconds < 5f))
            {
                if (GUILayout.Button("Preview one episode (no training)")) Launch(1, 1, seed, seconds, "", true);
                if (GUILayout.Button("Train from scratch")) Launch(episodes, areas, seed, seconds, "", false);
                if (GUILayout.Button("Resume training…")) SelectAndLaunch(false);
                if (GUILayout.Button("Evaluate checkpoint…")) SelectAndLaunch(true);
            }
        }
    }

    void SelectAndLaunch(bool evaluate)
    {
        string root = Path.GetDirectoryName(Application.dataPath);
        string runs = Path.Combine(root, "UserSettings", "GroundNavigationRuns");
        string path = EditorUtility.OpenFilePanel("Select navigation-policy.bin", Directory.Exists(runs) ? runs : root, "bin");
        if (!string.IsNullOrEmpty(path)) Launch(episodes, evaluate ? 1 : areas, seed, seconds, path, evaluate);
    }

    static bool OpenMap()
    {
        if (SceneManager.GetActiveScene().path == ScenePath && SceneManager.sceneCount == 1) return true;
        if (!Application.isBatchMode && !EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return false;
        EditorSceneManager.OpenScene(ScenePath, OpenSceneMode.Single);
        return true;
    }

    public static void StartBatch()
    {
        try
        {
            var args = Environment.GetCommandLineArgs();
            string Read(string flag, string fallback)
            {
                int index = Array.IndexOf(args, flag);
                if (index == -1) return fallback;
                if (index + 1 >= args.Length) throw new ArgumentException("Missing value for " + flag);
                return args[index + 1];
            }
            bool evaluate = Array.IndexOf(args, "-navigationEvaluate") >= 0;
            string checkpoint = Read("-navigationCheckpoint", "");
            if (evaluate && string.IsNullOrEmpty(checkpoint)) throw new ArgumentException("Evaluation requires a navigation checkpoint.");
            Launch(int.Parse(Read("-navigationEpisodes", "100"), CultureInfo.InvariantCulture),
                int.Parse(Read("-navigationAreas", "4"), CultureInfo.InvariantCulture),
                int.Parse(Read("-navigationSeed", "42"), CultureInfo.InvariantCulture),
                float.Parse(Read("-navigationSeconds", "60"), CultureInfo.InvariantCulture), checkpoint, evaluate);
        }
        catch (Exception error)
        {
            Debug.LogException(error);
            EditorApplication.Exit(1);
        }
    }

    static void Launch(int count, int parallel, int seed, float duration, string checkpoint, bool evaluate)
    {
        if (count < 1 || parallel < 1 || parallel > MaxAreas || !float.IsFinite(duration) || duration < 5f)
            throw new ArgumentException("Invalid episode count, parallel area count or duration.");
        if (EditorApplication.isPlayingOrWillChangePlaymode || !OpenMap()) return;
        SessionState.SetInt(Key + "Episodes", count);
        SessionState.SetInt(Key + "Areas", parallel);
        SessionState.SetInt(Key + "Seed", seed);
        SessionState.SetFloat(Key + "Seconds", duration);
        SessionState.SetString(Key + "Checkpoint", checkpoint);
        SessionState.SetBool(Key + "Evaluate", evaluate);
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
            var map = UnityEngine.Object.FindFirstObjectByType<GroundNavigationMap>();
            if (!map || map.gameObject.scene.path != ScenePath) throw new InvalidOperationException("Ground navigation map missing.");
            string checkpoint = SessionState.GetString(Key + "Checkpoint", "");
            var trainer = map.Begin(count, SessionState.GetInt(Key + "Areas", 4), SessionState.GetInt(Key + "Seed", 42),
                SessionState.GetFloat(Key + "Seconds", 60f), string.IsNullOrEmpty(checkpoint) ? null : checkpoint, SessionState.GetBool(Key + "Evaluate", false));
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
                bool ok = trainer && trainer.Finished && trainer.Error == null;
                if (ok) Debug.Log($"NAV_COMPLETED episodes={trainer.Completed}/{count} successes={trainer.Successes} output={trainer.SaveDirectory}");
                else Debug.LogError(trainer ? trainer.Error ?? "Ground navigation stopped." : "Ground navigation stopped.");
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
