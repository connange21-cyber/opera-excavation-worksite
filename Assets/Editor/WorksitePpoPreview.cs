using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

// The combined preview executes the same frozen networks and decision periods as the worker.
// Switching skill never recreates the machine or discards soil already loaded or deposited.
public sealed class WorksitePpoPreview : EditorWindow
{
    static readonly string[] Modes = { "drive", "pivot", "move", "scoop", "dump", "combined" };
    static readonly string[][] PhaseLabels = Array.ConvertAll(WorksiteJob.Stages, stage =>
    {
        var names = WorksiteJob.PhaseNames(stage);
        var labels = new string[names.Length];
        for (int i = 0; i < labels.Length; i++)
            labels[i] = WorksiteJob.StepId(stage, i + 1) + "  " + names[i];
        return labels;
    });
    const string Pending = "OperaSim.WorksitePreview.Pending";
    [SerializeField] int mode = 5;
    [SerializeField] int phaseIndex = -1;
    [SerializeField] string[] checkpoints = new string[5];
    [SerializeField] int seed = 42;
    [SerializeField] float seconds = 120, speed = 1;
    WorksitePpoWorker runner;
    string error;

    [MenuItem("Tools/OperaSim/Worksite PPO/Preview policies")]
    public static void Open() => GetWindow<WorksitePpoPreview>("Worksite PPO");

    bool Required(int index) => mode == 5 || mode == index ||
        (mode == WorksiteJob.MoveIndex && index < 2) || (mode == 4 && index == 3);

    void OnGUI()
    {
        bool playing = EditorApplication.isPlayingOrWillChangePlaymode;
        using (new EditorGUI.DisabledScope(playing))
        {
            int selected = EditorGUILayout.Popup("단계", mode, Modes);
            if (selected != mode) { mode = selected; phaseIndex = -1; }
            if (mode < WorksiteJob.Stages.Length)
            {
                var phases = PhaseLabels[mode];
                if (phaseIndex < 0 || phaseIndex >= phases.Length) phaseIndex = phases.Length - 1;
                phaseIndex = EditorGUILayout.Popup("시연할 보상 단계", phaseIndex, phases);
            }
            for (int i = 0; i < WorksiteJob.Stages.Length; i++)
            {
                if (!Required(i)) continue;
                using (new EditorGUILayout.HorizontalScope())
                {
                    checkpoints[i] = EditorGUILayout.TextField(WorksiteJob.Stages[i] + " .bin", checkpoints[i]);
                    if (GUILayout.Button("파일 선택", GUILayout.Width(70)))
                    {
                        string previous = checkpoints[i];
                        string folder = File.Exists(previous) ? Path.GetDirectoryName(previous) :
                            Path.Combine(Path.GetDirectoryName(Application.dataPath), "UserSettings");
                        string picked = EditorUtility.OpenFilePanel(WorksiteJob.Stages[i], folder, "bin");
                        if (picked.Length != 0) checkpoints[i] = picked;
                    }
                }
            }
            seed = EditorGUILayout.IntField("맵 시드", seed);
            seconds = EditorGUILayout.FloatField("제한 시간 (시뮬레이션 초)", seconds);
            speed = EditorGUILayout.Slider("시연 배속", speed, 1, 100);
            if (GUILayout.Button("시연 시작")) StartPreview();
        }
        if (!string.IsNullOrEmpty(error)) EditorGUILayout.HelpBox(error, MessageType.Error);
        if (runner)
        {
            EditorGUILayout.LabelField("상태", runner.Status);
            if (mode == 5 && runner.Running)
            {
                EditorGUILayout.Space();
                EditorGUILayout.LabelField("실행할 하위 정책", EditorStyles.boldLabel);
                using (new EditorGUILayout.HorizontalScope())
                    foreach (string skill in new[] { "move", "scoop", "dump" })
                        if (GUILayout.Button(skill)) runner.SelectSkill(skill);
                var site = FindFirstObjectByType<ExcavationWorksite>();
                using (new EditorGUILayout.HorizontalScope())
                {
                    if (GUILayout.Button("이동 목표 = 절토부 중심")) SetTarget(site, site.Map.DigZone);
                    if (GUILayout.Button("이동 목표 = 성토부 중심")) SetTarget(site, site.Map.FillZone);
                }
            }
            if (GUILayout.Button("시연 종료")) EditorApplication.ExitPlaymode();
        }
    }

    static void SetTarget(ExcavationWorksite site, Bounds zone)
    {
        Vector3 target = zone.center;
        target.y = site.Map.SurfaceY(target) + .04f;
        site.SetTravelTarget(target);
    }

    void StartPreview()
    {
        try
        {
            if (seconds <= 0 || !float.IsFinite(seconds)) throw new ArgumentException("양수인 제한 시간을 지정하세요.");
            for (int i = 0; i < checkpoints.Length; i++)
                if (Required(i) && !File.Exists(checkpoints[i]))
                    throw new FileNotFoundException(WorksiteJob.Stages[i] + " 정책 파일을 선택하세요.");
            if (SceneManager.GetActiveScene().path != WorksitePpoWorkerBuild.ScenePath)
            {
                if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
                EditorSceneManager.OpenScene(WorksitePpoWorkerBuild.ScenePath);
            }
            var settings = new WorksiteJob { stage = Modes[mode], policy = mode < 5 ? checkpoints[mode] : null,
                drive = checkpoints[0], pivot = checkpoints[1], move = checkpoints[2], scoop = checkpoints[3],
                dump = checkpoints[4], phase = mode < WorksiteJob.Stages.Length ? phaseIndex + 1 : 0,
                seconds = seconds, timeScale = speed, seed = seed, evaluate = true };
            SessionState.SetString(Pending, JsonUtility.ToJson(settings));
            error = null;
            EditorApplication.EnterPlaymode();
        }
        catch (Exception exception) { error = exception.Message; }
    }

    void Update()
    {
        if (!EditorApplication.isPlaying) return;
        string json = SessionState.GetString(Pending, "");
        if (json.Length == 0) return;
        var site = FindFirstObjectByType<ExcavationWorksite>();
        if (!site || !site.Map) return;
        SessionState.EraseString(Pending);
        try
        {
            runner = new GameObject("Worksite policy preview").AddComponent<WorksitePpoWorker>();
            runner.BeginPreview(JsonUtility.FromJson<WorksiteJob>(json));
        }
        catch (Exception exception)
        {
            error = exception.Message;
            Debug.LogException(exception);
            EditorApplication.ExitPlaymode();
        }
        Repaint();
    }

    void OnInspectorUpdate() { if (runner) Repaint(); }
}
