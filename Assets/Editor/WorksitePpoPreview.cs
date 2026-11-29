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
    static readonly string[] PivotGoalSettings = { "medium", "near", "native", null };
    static readonly string[] PivotGoalLabels = { "APPO · 중거리 (12–65°)", "APPO · 근거리 (12–30°)",
                                                "APPO · 원래 목표", "기존 PPO · 원래 목표" };
    static readonly string[][] PhaseLabels = Array.ConvertAll(WorksiteJob.Stages, stage =>
    {
        var names = WorksiteJob.PhaseNames(stage);
        var labels = new string[names.Length];
        for (int i = 0; i < labels.Length; i++)
            labels[i] = WorksiteJob.StepId(stage, i + 1) + "  " + names[i];
        return labels;
    });
    const string Pending = "OperaSim.WorksitePreview.V3.Pending";
    const string MapOnly = "OperaSim.WorksitePreview.V3.MapOnly";
    const string RoundCount = "OperaSim.WorksitePreview.V3.RoundCount";
    const string PivotTrial = "OperaSim.WorksitePreview.V3.PivotTrial";
    const string PivotTrialYaw = "OperaSim.WorksitePreview.V3.PivotTrialYaw";
    [SerializeField] int mode, phaseIndex;
    [SerializeField] int pivotGoalIndex;
    [SerializeField] string[] checkpoints = new string[5];
    [SerializeField] int seed = 42;
    [SerializeField] int previewRounds = 1;
    [SerializeField] float seconds = 60, speed = 1;
    [SerializeField] float manualPivotYaw = 35f;
    WorksitePpoWorker runner;
    string error, mapStatus;

    [MenuItem("Tools/OperaSim/Worksite PPO/Preview policies")]
    public static void Open() => GetWindow<WorksitePpoPreview>("Worksite PPO v3");

    [MenuItem("Tools/OperaSim/Worksite PPO/Manual pivot experiment")]
    public static void StartManualPivot()
    {
        var window = GetWindow<WorksitePpoPreview>("Worksite PPO v3");
        window.mode = Array.IndexOf(Modes, "pivot");
        window.phaseIndex = 1;
        window.seed = 180221;
        window.speed = 1;
        window.manualPivotYaw = 35f;
        window.StartPreview(true, pivotTrial: true);
    }

    [MenuItem("Tools/OperaSim/Worksite PPO/Manual pivot experiment", true)]
    static bool CanStartManualPivot() => !EditorApplication.isPlayingOrWillChangePlaymode;

    bool Required(int index) => mode == 5 || mode == index ||
        (mode == WorksiteJob.MoveIndex && index < 2) || (mode == 4 && index == 3);

    void OnGUI()
    {
        bool playing = EditorApplication.isPlayingOrWillChangePlaymode;
        using (new EditorGUI.DisabledScope(playing))
        {
            int selected = EditorGUILayout.Popup("단계", mode, Modes);
            if (selected != mode) { mode = selected; phaseIndex = 0; }
            if (mode < WorksiteJob.Stages.Length)
            {
                var phases = PhaseLabels[mode];
                if (phaseIndex < 0 || phaseIndex >= phases.Length) phaseIndex = 0;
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
            using (new EditorGUILayout.HorizontalScope())
            {
                seed = EditorGUILayout.IntField("첫 판 맵 시드", seed);
                if (GUILayout.Button("새 시드", GUILayout.Width(70))) seed = Guid.NewGuid().GetHashCode();
            }
            seconds = EditorGUILayout.FloatField("제한 시간 (시뮬레이션 초)", seconds);
            speed = EditorGUILayout.Slider("시연 배속", speed, 1, 100);
            if (GUILayout.Button("맵만 보기 · 수동 조작")) StartPreview(true);
            if (Modes[mode] == "pivot" && phaseIndex == 1)
            {
                manualPivotYaw = EditorGUILayout.Slider("수동 실험 목표 회전각 (°)", manualPivotYaw, -180f, 180f);
                if (GUILayout.Button("피벗 실험 수동 조작 (버킷 마찰 1.0)")) StartPreview(true, pivotTrial: true);
            }
            if (Modes[mode] == "pivot" && phaseIndex >= 1)
                pivotGoalIndex = EditorGUILayout.Popup("정책 시연 목표", pivotGoalIndex, PivotGoalLabels);
            previewRounds = Mathf.Max(1, EditorGUILayout.IntField(
                new GUIContent("시연 판수", "첫 판은 입력한 맵 시드로 시작하고, 이후에는 매 판 새 시드를 뽑습니다."), previewRounds));
            if (GUILayout.Button("시연 시작")) StartPreview(false);
        }
        if (!string.IsNullOrEmpty(error)) EditorGUILayout.HelpBox(error, MessageType.Error);
        if (runner)
        {
            EditorGUILayout.LabelField(runner.PreviewComplete ? "시연 완료" : "시연 회차",
                $"{runner.PreviewRound} / {runner.PreviewRounds}   ·   맵 시드 {runner.PreviewSeed}");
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
        }
        if (EditorApplication.isPlaying && mapStatus != null) EditorGUILayout.LabelField("상태", mapStatus);
        if (EditorApplication.isPlaying && (runner || mapStatus != null) && GUILayout.Button("시연 종료"))
            EditorApplication.ExitPlaymode();
    }

    static void SetTarget(ExcavationWorksite site, Bounds zone)
    {
        Vector3 target = zone.center;
        target.y = site.Map.SurfaceY(target) + .04f;
        site.SetTravelTarget(target);
    }

    void StartPreview(bool mapOnly, bool pivotTrial = false)
    {
        try
        {
            if (!mapOnly && (seconds <= 0 || !float.IsFinite(seconds))) throw new ArgumentException("양수인 제한 시간을 지정하세요.");
            for (int i = 0; i < checkpoints.Length; i++)
                if (!mapOnly && Required(i) && !File.Exists(checkpoints[i]))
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
            if (!mapOnly && settings.stage == "pivot" && settings.phase >= 2)
                settings.pivotGoal = PivotGoalSettings[pivotGoalIndex];
            SessionState.SetBool(MapOnly, mapOnly);
            if (!mapOnly) SessionState.SetInt(RoundCount, previewRounds);
            SessionState.SetBool(PivotTrial, pivotTrial);
            if (pivotTrial) SessionState.SetFloat(PivotTrialYaw, manualPivotYaw);
            SessionState.SetString(Pending, JsonUtility.ToJson(settings));
            mapStatus = null;
            error = null;
            EditorApplication.EnterPlaymode();
        }
        catch (Exception exception) { error = exception.Message; }
    }

    // Play Mode can focus the Game tab before the worksite has finished its Start callbacks.
    void OnEnable()
    {
        EditorApplication.update += LaunchPendingPreview;
        EditorApplication.playModeStateChanged += OnPlayModeChanged;
    }

    void OnDisable()
    {
        EditorApplication.update -= LaunchPendingPreview;
        EditorApplication.playModeStateChanged -= OnPlayModeChanged;
    }

    static void OnPlayModeChanged(PlayModeStateChange state)
    {
        if (state == PlayModeStateChange.ExitingPlayMode || state == PlayModeStateChange.EnteredEditMode)
            SessionState.EraseString(Pending);
    }

    void LaunchPendingPreview()
    {
        if (!EditorApplication.isPlaying) return;
        string json = SessionState.GetString(Pending, "");
        if (json.Length == 0) return;
        var site = FindFirstObjectByType<ExcavationWorksite>();
        if (!site || !site.Map) return;
        SessionState.EraseString(Pending);
        try
        {
            var job = JsonUtility.FromJson<WorksiteJob>(json);
            if (SessionState.GetBool(MapOnly, false))
            {
                site.BeginStage(job.seed, job.stage, job.phase, manual: true);
                if (SessionState.GetBool(PivotTrial, false))
                    site.gameObject.AddComponent<PivotManualTrial>().RelativeGoal = SessionState.GetFloat(PivotTrialYaw, 35f);
                Time.timeScale = job.timeScale;
                mapStatus = $"{job.stage}   ·   시드 {job.seed}   ·   수동 조작";
                FrameCamera(site);
            }
            else
            {
                runner = new GameObject("Worksite policy preview").AddComponent<WorksitePpoWorker>();
                runner.PreviewRoundStarted += FrameCamera;
                runner.BeginPreview(job, SessionState.GetInt(RoundCount, 1));
            }
        }
        catch (Exception exception)
        {
            error = exception.Message;
            Debug.LogException(exception);
            EditorApplication.ExitPlaymode();
        }
        Repaint();
    }

    static void FrameCamera(ExcavationWorksite site)
    {
        Camera camera = Camera.main;
        if (!camera || !camera.orthographic) return;
        Bounds framing = site.Map.DigZone;
        if (!site.Map.VirtualGoal) framing.Encapsulate(site.Map.FillZone);
        foreach (Renderer part in site.Map.Machine.GetComponentsInChildren<Renderer>())
            framing.Encapsulate(part.bounds);
        camera.transform.position = framing.center - camera.transform.forward * 20f;
        camera.orthographicSize = (framing.extents.magnitude + 1f) / Mathf.Min(1f, camera.aspect);
    }

    void OnInspectorUpdate() { if (runner) Repaint(); }
}
