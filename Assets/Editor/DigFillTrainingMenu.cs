using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

public static class DigFillTrainingMenu
{
    public const string ScenePath = "Assets/Scenes/DigAndFillTraining.unity";
    public const string RandomizedScenePath = "Assets/Scenes/DigAndFillRandomized.unity";
    const string PlaybackCheckpoint = "OperaSim.DigFill.PlaybackCheckpoint";

    internal static string ActiveTrainingScene
    {
        get
        {
            string path = SceneManager.GetActiveScene().path;
            return path == ScenePath || path == RandomizedScenePath ? path : null;
        }
    }

    [MenuItem("Tools/OperaSim/Start dig and fill training")]
    public static void Run() => RunInScene(ScenePath);

    internal static void RunInScene(string scenePath)
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode) return;
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        EditorSceneManager.OpenScene(scenePath);
        EditorApplication.isPlaying = true;
    }

    [MenuItem("Tools/OperaSim/Play trained dig and fill policy")]
    static void PlayTrainedPolicy() => SelectPlayback("DigFillRuns", "Open a saved dig and fill policy", ScenePath);

    [MenuItem("Tools/OperaSim/Play trained dig-only PPO policy")]
    static void PlayTrainedDigOnlyPolicy() => SelectPlayback("DigOnlyRuns", "Open a saved Dig-only PPO policy", ActiveTrainingScene);

    static void SelectPlayback(string runsFolder, string title, string scenePath)
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode) return;
        string directory = Path.GetFullPath(Path.Combine(Application.dataPath, "../UserSettings", runsFolder));
        if (!Directory.Exists(directory)) directory = Path.GetDirectoryName(directory);
        string path = EditorUtility.OpenFilePanel(title, directory, "bin");
        if (!string.IsNullOrEmpty(path)) PlayCheckpoint(path, scenePath);
    }

    internal static void PlayCheckpoint(string path, string scenePath = null)
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode) return;
        if (!Application.isBatchMode && !EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        if (string.IsNullOrEmpty(scenePath))
        {
            scenePath = DigFillTrainingAgent.GetCheckpointTrainingScene(path);
            if (string.IsNullOrEmpty(scenePath)) scenePath = ScenePath;
        }
        if (!AssetDatabase.LoadAssetAtPath<SceneAsset>(scenePath))
            throw new FileNotFoundException("The saved training scene could not be found in this project.", scenePath);
        EditorSceneManager.OpenScene(scenePath);
        SessionState.SetString(PlaybackCheckpoint, path);
        EditorApplication.isPlaying = true;
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void LoadPlayback()
    {
        string path = SessionState.GetString(PlaybackCheckpoint, "");
        if (string.IsNullOrEmpty(path)) return;
        SessionState.EraseString(PlaybackCheckpoint);
        var agent = Object.FindFirstObjectByType<DigFillTrainingAgent>();
        if (!agent)
        {
            Debug.LogError("Training scene is missing its agent.");
            EditorApplication.isPlaying = false;
            return;
        }
        Time.timeScale = 1f;
        agent.ConfigurePlayback(path);
    }
}
