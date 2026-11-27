using System;
using System.Globalization;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class PivotDriveManagerBatch
{
    const string ScenePath = "Assets/Scenes/PivotDriveFlat.unity";
    const string Pending = "OperaSim.PivotDriveManager.BatchPending";

    // PowerShell에서 들어올 때도 Inspector와 동일한 평지 씬과 런타임을 사용한다.
    public static void Start()
    {
        try
        {
            if (!Application.isBatchMode) throw new InvalidOperationException("Use Play in PivotDriveFlat for an interactive run.");
            EditorSceneManager.OpenScene(ScenePath);
            SessionState.SetBool(Pending, true);
            EditorApplication.isPlaying = true;
        }
        catch (Exception ex) { Fail(ex); }
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void OnPlay()
    {
        if (!Application.isBatchMode || !SessionState.GetBool(Pending, false)) return;
        SessionState.EraseBool(Pending);
        try
        {
            var map = UnityEngine.Object.FindAnyObjectByType<PivotDriveNavigation>();
            if (!map || !map.isActiveAndEnabled || map.gameObject.scene.path != ScenePath)
                throw new InvalidOperationException("Active PivotDriveNavigation missing in " + ScenePath);

            string[] args = Environment.GetCommandLineArgs();
            string Read(string flag, string fallback = null)
            {
                int index = Array.IndexOf(args, flag);
                if (index < 0) return fallback;
                if (index + 1 >= args.Length) throw new ArgumentException("Missing value for " + flag);
                return args[index + 1];
            }
            string PolicyFile(string flag, bool required)
            {
                string value = Read(flag);
                if (string.IsNullOrWhiteSpace(value) && !required) return null;
                if (!File.Exists(value)) throw new FileNotFoundException("Checkpoint missing for " + flag, value);
                return Path.GetFullPath(value);
            }
            bool evaluate = Array.IndexOf(args, "-managerEvaluate") >= 0;
            string drive = PolicyFile("-managerDrive", true);
            string pivot = PolicyFile("-managerPivot", true);
            string checkpoint = PolicyFile("-managerCheckpoint", evaluate);
            var culture = CultureInfo.InvariantCulture;
            int episodes = int.Parse(Read("-managerEpisodes", "100"), culture);
            int areas = int.Parse(Read("-managerAreas", "4"), culture);
            int seed = int.Parse(Read("-managerSeed", "42"), culture);
            float seconds = float.Parse(Read("-managerSeconds", "60"), culture);
            float scale = float.Parse(Read("-managerTimeScale", "100"), culture);

            // AfterSceneLoad는 Start보다 앞선다. 실행 중인 복사본만 구성하므로 씬의 저장값은 보존된다.
            map.ConfigureManagerRun(evaluate, drive, pivot, checkpoint, episodes, areas, seed, seconds, scale);
            double deadline = EditorApplication.timeSinceStartup + 60;
            EditorApplication.update += Watch;

            void Watch()
            {
                var runner = map ? map.ManagerTraining : null;
                string error = map ? map.ManagerStartupError : "PivotDriveFlat scene closed.";
                if (string.IsNullOrEmpty(error) && runner) error = runner.Error;
                if (!runner && EditorApplication.timeSinceStartup > deadline) error = "Manager did not start.";
                if (string.IsNullOrEmpty(error) && EditorApplication.isPlaying && (!runner || !runner.Finished)) return;
                EditorApplication.update -= Watch;
                if (!string.IsNullOrEmpty(error) || !runner || !runner.Finished)
                {
                    Fail(new InvalidOperationException(error ?? "Manager stopped before completion."));
                    return;
                }
                Debug.Log($"MANAGER_COMPLETED episodes={runner.Completed} successes={runner.Successes} output={runner.SaveDirectory}");
                EditorApplication.Exit(0);
            }
        }
        catch (Exception ex) { Fail(ex); }
    }

    static void Fail(Exception ex)
    {
        Debug.LogException(ex);
        EditorApplication.Exit(1);
    }
}
