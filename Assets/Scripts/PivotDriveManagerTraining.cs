using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;

[DefaultExecutionOrder(-100)]
public sealed class PivotDriveManagerTraining : MonoBehaviour
{
    const float ParkReward = 10f;
    const int SnapshotInterval = 1000;
    public bool Finished { get; private set; }
    public string Error { get; private set; }
    public string SaveDirectory { get; private set; }
    public int Completed { get; private set; }
    public int Successes { get; private set; }

    sealed class Trial
    {
        public BucketPivotArea Rig;
        public PivotDriveManagerArea Area;
        public Vector3 Origin, Destination;
        public int Episode, DriveSelections, PivotSelections, LastSkill = -1;
        public float Settling, DecisionStart;
        public readonly float[] Observations = new float[PivotDriveManagerArea.ObservationCount];
    }

    [Serializable]
    sealed class RunInfo
    {
        public string drivePolicy, pivotPolicy, parentCheckpoint;
        public int seed, areas, startingEpisode, targetEpisode;
        public float episodeSeconds, parkReward, parkingRadiusMeters;
        public bool randomGoals;
        public Vector3 spawnPosition, sceneGoalPosition;
        public float spawnYaw;
    }

    GameObject prefab;
    BoxCollider ground;
    Transform template, goalMarker;
    RunInfo settings;
    DigOnlyPpoPolicy manager, drive, pivot;
    Trial[] trials;
    List<DigOnlyPpoPolicy.Step>[] paths;
    int active;
    bool evaluate, newBatch;
    string csv, checkpoint;

    public void Configure(GameObject prefab, BoxCollider ground, Transform spawn, Transform goal,
        bool randomGoals, int episodes, int areas, int seed, float seconds,
        string drivePath, string pivotPath, string managerPath, bool evaluate)
    {
        if (!prefab || !ground || !spawn || !goal || episodes < 1 || areas < 1 ||
            areas > StraightDriveTraining.MaxAreas || !float.IsFinite(seconds) || seconds < 5f)
            throw new ArgumentException("맵 연결, 목표 에피소드 수, 작업장 수 또는 제한 시간을 확인하세요.");
        if (evaluate && string.IsNullOrWhiteSpace(managerPath))
            throw new ArgumentException("평가에는 학습한 상위 정책 체크포인트가 필요합니다.");

        this.prefab = prefab;
        this.ground = ground;
        goalMarker = goal;
        var stopDisc = goal.Find("Stop radius");
        if (stopDisc)
        {
            // 씬 원판의 X/Z 스케일은 지름이다. 상위 모드에서만 성공 반경에 맞춘다.
            float diameter = 2f * PivotDriveManagerArea.ParkingRadiusMeters;
            stopDisc.localScale = new Vector3(diameter, stopDisc.localScale.y, diameter);
        }
        this.evaluate = evaluate;
        settings = new RunInfo {
            drivePolicy = PolicyPath(drivePath), pivotPolicy = PolicyPath(pivotPath),
            parentCheckpoint = string.IsNullOrWhiteSpace(managerPath) ? "" : PolicyPath(managerPath),
            seed = seed, areas = areas, targetEpisode = episodes, episodeSeconds = seconds, parkReward = ParkReward,
            parkingRadiusMeters = PivotDriveManagerArea.ParkingRadiusMeters,
            randomGoals = randomGoals, spawnPosition = spawn.position, sceneGoalPosition = goal.position,
            spawnYaw = spawn.eulerAngles.y
        };
        // 두 전문가는 추론 전용으로 한 번만 읽는다. Train/Save를 호출하는 대상은 아래 manager 하나다.
        drive = DigOnlyPpoPolicy.Load(settings.drivePolicy, StraightDriveTraining.ObservationCount,
            StraightDriveTraining.ActionCount);
        pivot = DigOnlyPpoPolicy.LoadBucketPivot(settings.pivotPolicy,
            PivotDriveManagerArea.ObservationCount - StraightDriveTraining.ObservationCount, BucketPivotArea.ActionCount);
        manager = settings.parentCheckpoint.Length > 0
            ? DigOnlyPpoPolicy.LoadPivotDriveManager(settings.parentCheckpoint, PivotDriveManagerArea.ObservationCount, PivotDriveManagerArea.ActionCount)
            : DigOnlyPpoPolicy.CreatePivotDriveManager(PivotDriveManagerArea.ObservationCount, seed, PivotDriveManagerArea.ActionCount);
        Completed = evaluate ? 0 : manager.Episodes;
        settings.startingEpisode = Completed;
        if (episodes <= Completed) throw new ArgumentException($"누적 목표 회차를 {Completed}보다 크게 설정하세요.");

        template = new GameObject("Inactive manager spawn parent").transform;
        template.SetParent(transform, false);
        template.gameObject.SetActive(false);
        trials = new Trial[Math.Min(areas, episodes - Completed)];
        paths = new List<DigOnlyPpoPolicy.Step>[trials.Length];
        for (int i = 0; i < paths.Length; i++) paths[i] = new List<DigOnlyPpoPolicy.Step>();
        if (!evaluate)
        {
            SaveDirectory = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "UserSettings", "PivotDriveManagerRuns",
                $"{DateTime.Now:yyyyMMdd-HHmmss}_seed{seed}_{Guid.NewGuid():N}"));
            Directory.CreateDirectory(SaveDirectory);
            checkpoint = Path.Combine(SaveDirectory, "manager-policy.bin");
            csv = Path.Combine(SaveDirectory, "episodes.csv");
            File.WriteAllText(Path.Combine(SaveDirectory, "run.json"), JsonUtility.ToJson(settings, true));
            File.WriteAllText(csv, "episode,area,initial_distance_m,initial_bearing_deg,goal_x,goal_z,final_distance_m," +
                "drive_choices,pivot_choices,reward,success,sim_seconds,end_reason\n");
        }
        Debug.Log($"MANAGER_START completed={Completed}/{episodes} evaluate={evaluate} areas={trials.Length} output={SaveDirectory}");
        BeginBatch();
    }

    static string PolicyPath(string path)
    {
        if (string.IsNullOrWhiteSpace(path)) throw new ArgumentException("정책 .bin 파일을 선택하세요.");
        return Path.GetFullPath(Path.Combine(Path.GetDirectoryName(Application.dataPath), path));
    }

    void BeginBatch()
    {
        active = Math.Min(trials.Length, settings.targetEpisode - Completed);
        if (!evaluate) active = Math.Min(active, SnapshotInterval - Completed % SnapshotInterval);
        newBatch = false;
        for (int i = 0; i < trials.Length; i++)
        {
            trials[i]?.Rig.Dispose();
            trials[i] = null;
            if (i >= active) continue;
            // 반경 20m 작업장 경계에서도 이웃 굴착기의 버킷이 닿지 않게 배치한다.
            Vector3 offset = new Vector3(i % 4 * 60f, 0f, i / 4 * 60f);
            var origin = settings.spawnPosition + offset;
            var destination = settings.sceneGoalPosition + offset;
            int episode = Completed + i + 1;
            if (settings.randomGoals)
                GroundNavigationState.SampleGoal(settings.seed, episode, origin, settings.spawnYaw, out destination, out _, out _, out _);
            destination.y = settings.sceneGoalPosition.y;
            var rig = BucketPivotArea.Create(prefab, template, transform, origin, ground, settings.spawnYaw);
            trials[i] = new Trial { Rig = rig, Episode = episode, Origin = origin, Destination = destination };
            paths[i].Clear();
            if (i == 0) goalMarker.position = destination;
        }
    }

    void FixedUpdate()
    {
        if (trials == null || Finished || Error != null) return;
        try
        {
            if (newBatch) BeginBatch();
            bool allDone = true;
            for (int i = 0; i < active; i++)
            {
                var t = trials[i];
                if (t.Area == null || !t.Area.Done) Tick(t, paths[i], Time.fixedDeltaTime);
                allDone &= t.Area != null && t.Area.Done;
            }
            if (allDone) FinishBatch();
        }
        catch (Exception exception)
        {
            Error = exception.Message;
            Debug.LogException(exception, this);
        }
    }

    void Tick(Trial t, List<DigOnlyPpoPolicy.Step> path, float dt)
    {
        if (t.Area == null)
        {
            t.Settling += dt;
            t.Rig.Act(BucketPivotArea.Hold, dt);
            // 접지 대기는 해당 작업장에만 적용한다. 불안정한 자세는 해당 에피소드의 종료 조건에서 처리한다.
            if (t.Settling < 1.5f || (t.Rig.GroundedCount != 6 && t.Settling < 6f)) return;
            t.Area = new PivotDriveManagerArea(t.Rig, t.Destination, drive, pivot, settings.episodeSeconds);
        }
        var area = t.Area;
        if (area.NeedsDecision)
        {
            // 같은 순간의 주행 8개 + 회전 30개를 하나의 상위 상태로 관측한다.
            area.Observe(t.Observations);
            if (evaluate) t.LastSkill = manager.BestAction(t.Observations);
            else
            {
                // Decide는 softmax 확률로 0/1을 뽑고 PPO 갱신에 필요한 당시 로그 확률·가치를 저장한다.
                var decision = manager.Decide(t.Observations);
                t.LastSkill = decision.Action;
                path.Add(decision);
            }
            if (t.LastSkill == 0) t.DriveSelections++; else t.PivotSelections++;
            t.DecisionStart = area.Elapsed;
            area.Select(t.LastSkill);
        }
        area.Tick(dt);
        if (!evaluate && (area.NeedsDecision || area.Done))
        {
            // 하나의 상위 행동은 여러 물리 스텝을 소비한다. 성공한 마지막 행동에만 +10을 한 번 기록한다.
            var decision = path[path.Count - 1];
            decision.DurationSeconds = Mathf.Max(dt, area.Elapsed - t.DecisionStart);
            decision.Reward = area.Done && area.Success ? ParkReward : 0f;
        }
    }

    void FinishBatch()
    {
        if (!evaluate) manager.Train(paths, active);
        var rows = new StringBuilder();
        for (int i = 0; i < active; i++)
        {
            var t = trials[i];
            var area = t.Area;
            var direction = Vector3.ProjectOnPlane(t.Destination - t.Origin, Vector3.up);
            float bearing = Mathf.DeltaAngle(settings.spawnYaw, Mathf.Atan2(direction.x, direction.z) * Mathf.Rad2Deg);
            float reward = area.Success ? ParkReward : 0f;
            if (area.Success) Successes++;
            rows.AppendFormat(CultureInfo.InvariantCulture,
                "{0},{1},{2:F3},{3:F2},{4:F3},{5:F3},{6:F3},{7},{8},{9:F1},{10},{11:F2},{12}\n",
                t.Episode, i + 1, direction.magnitude, bearing, t.Destination.x, t.Destination.z, area.Distance,
                t.DriveSelections, t.PivotSelections, reward, area.Success ? 1 : 0, area.Elapsed, area.EndReason);
            Debug.Log($"MANAGER_EPISODE episode={t.Episode}/{settings.targetEpisode} drive={t.DriveSelections} pivot={t.PivotSelections} reward={reward} end={area.EndReason}");
        }
        if (!evaluate)
        {
            File.AppendAllText(csv, rows.ToString());
            manager.Save(checkpoint);
            if (manager.Episodes % SnapshotInterval == 0) SaveSnapshot();
        }
        Completed += active;
        Finished = Completed >= settings.targetEpisode;
        newBatch = !Finished;
        if (Finished) Debug.Log($"MANAGER_RESULT completed={Completed} successes={Successes} output={SaveDirectory}");
    }

    void SaveSnapshot()
    {
        string folder = Path.Combine(SaveDirectory, "checkpoints", $"episode-{manager.Episodes:D6}");
        string staging = folder + ".tmp-" + Guid.NewGuid().ToString("N");
        Directory.CreateDirectory(staging);
        File.Copy(csv, Path.Combine(staging, "episodes.csv"));
        File.Copy(checkpoint, Path.Combine(staging, "manager-policy.bin"));
        Directory.Move(staging, folder);
        Debug.Log($"MANAGER_CHECKPOINT episode={manager.Episodes} path={folder}");
    }

    void OnGUI()
    {
        if (Application.isBatchMode || trials == null || trials[0] == null) return;
        var t = trials[0];
        string skill = t.LastSkill < 0 ? "접지 대기" : t.LastSkill == 0 ? "주행" : "회전";
        GUILayout.BeginArea(new Rect(12, 12, 485, 120), GUI.skin.box);
        GUILayout.Label($"상위 PPO · {(evaluate ? "평가" : "학습")} · 완료 {Completed}/{settings.targetEpisode} · 이번 실행 성공 {Successes}");
        GUILayout.Label($"첫 작업장 · 에피소드 {t.Episode} · 선택 {skill} · 주행 {t.DriveSelections}회 / 회전 {t.PivotSelections}회");
        if (t.Area != null) GUILayout.Label($"목표 거리 {t.Area.Distance:F2} m · {t.Area.Elapsed:F1}/{settings.episodeSeconds:F0} s · {t.Area.EndReason}");
        if (Error != null) GUILayout.Label(Error);
        GUILayout.EndArea();
    }
}
