using System;
using System.IO;
using UnityEngine;

[DefaultExecutionOrder(-100)]
public sealed class PivotDriveNavigation : MonoBehaviour
{
    public enum RunMode
    {
        [InspectorName("회전 후 주행")] Combined = 0,
        [InspectorName("주행만")] DriveOnly = 1,
        [InspectorName("회전만")] PivotOnly = 2,
        [InspectorName("상위 PPO 학습")] ManagerTrain = 3,
        [InspectorName("상위 PPO 평가")] ManagerEvaluate = 4
    }

    [SerializeField] GameObject machinePrefab;
    [SerializeField] BoxCollider ground;
    [SerializeField] Transform spawn, goal;
    [SerializeField] RunMode runMode;
    [SerializeField] bool randomizeGoalOnPlay = true;
    [SerializeField] bool limitRandomDriveGoalToAxis;
    [SerializeField] string pivotPolicyPath, drivePolicyPath;
    [SerializeField] string managerPolicyPath;
    [SerializeField, Min(1)] int managerEpisodes = 100;
    [SerializeField, Range(1, StraightDriveTraining.MaxAreas)] int managerAreas = 1;
    [SerializeField] int managerSeed = 42;
    [SerializeField, Min(5f)] float managerEpisodeSeconds = 60f;
    [SerializeField, Min(.01f)] float managerTimeScale = 12f;

    public PivotDriveManagerTraining ManagerTraining { get; private set; }
    public string ManagerStartupError { get; private set; }
    bool managerBatch, changedClock;
    float previousScale, previousMaximumDelta;

    // 배치 실행도 Inspector와 같은 씬에서 같은 시작 경로를 사용한다.
    public void ConfigureManagerRun(bool evaluate, string drivePath, string pivotPath, string managerPath,
        int episodes, int areas, int seed, float seconds, float timeScale)
    {
        managerBatch = true;
        runMode = evaluate ? RunMode.ManagerEvaluate : RunMode.ManagerTrain;
        drivePolicyPath = drivePath;
        pivotPolicyPath = pivotPath;
        managerPolicyPath = managerPath;
        managerEpisodes = episodes;
        managerAreas = areas;
        managerSeed = seed;
        managerEpisodeSeconds = seconds;
        managerTimeScale = timeScale;
    }

    enum Phase { Preview, Settling, Pivoting, RaisingBucket, Driving, Complete, Stopped }
    Phase phase;
    BucketPivotArea rig;
    DiffDriveController tracks;
    BucketPivotTraining.Playback pivot;
    NavigationDrivePolicy drive;
    Vector3 destination;
    float travelYaw, elapsed, clearanceTime;
    string message, approach, lastTransition;

    void Start()
    {
        try
        {
            if (!machinePrefab || !ground || !goal || !spawn)
                throw new InvalidOperationException("맵의 굴착기, 지면, 출발점, 목표점 연결을 확인하세요.");
            if (runMode == RunMode.ManagerTrain || runMode == RunMode.ManagerEvaluate)
            {
                // 이 분기에서는 아래의 규칙 기반 ChooseApproach 대신 상위 PPO가 제어권을 선택한다.
                bool evaluate = runMode == RunMode.ManagerEvaluate;
                float scale = evaluate && !managerBatch ? 1f : managerTimeScale;
                if (!float.IsFinite(scale) || scale <= 0f)
                    throw new ArgumentException("상위 PPO 배속은 0보다 큰 유한한 값이어야 합니다.");
                ManagerTraining = gameObject.AddComponent<PivotDriveManagerTraining>();
                ManagerTraining.Configure(machinePrefab, ground, spawn, goal, randomizeGoalOnPlay,
                    managerEpisodes, managerAreas, managerSeed, managerEpisodeSeconds, drivePolicyPath,
                    pivotPolicyPath, managerPolicyPath, evaluate);
                previousScale = Time.timeScale;
                previousMaximumDelta = Time.maximumDeltaTime;
                changedClock = true;
                Time.timeScale = scale;
                if (scale > 1f) Time.maximumDeltaTime = Mathf.Max(previousMaximumDelta, 1f);
                return;
            }
            var template = new GameObject("Inactive spawn parent");
            template.SetActive(false);
            template.transform.SetParent(transform, false);
            rig = BucketPivotArea.Create(machinePrefab, template.transform, transform,
                spawn.position, ground, spawn.eulerAngles.y, runMode == RunMode.DriveOnly);
            tracks = rig.Chassis.GetComponent<DiffDriveController>();
            if (randomizeGoalOnPlay) SetRandomGoal();
            destination = goal.position;
            bool usePivot = runMode != RunMode.DriveOnly;
            bool useDrive = runMode != RunMode.PivotOnly;
            if ((usePivot && string.IsNullOrWhiteSpace(pivotPolicyPath)) ||
                (useDrive && string.IsNullOrWhiteSpace(drivePolicyPath)))
            {
                string required = runMode switch
                {
                    RunMode.DriveOnly => "drive-policy.bin",
                    RunMode.PivotOnly => "pivot-policy.bin",
                    _ => "pivot-policy.bin 및 drive-policy.bin"
                };
                message = $"미리보기 · 재생을 멈추고 Inspector에서 {required} 파일을 선택하세요.";
                return;
            }
            string project = Path.GetDirectoryName(Application.dataPath);
            if (usePivot) pivot = new BucketPivotTraining.Playback(Path.GetFullPath(Path.Combine(project, pivotPolicyPath)));
            if (useDrive) drive = new NavigationDrivePolicy(Path.GetFullPath(Path.Combine(project, drivePolicyPath)));
            phase = Phase.Settling;
            message = "접지 대기";
        }
        catch (Exception ex)
        {
            if (runMode == RunMode.ManagerTrain || runMode == RunMode.ManagerEvaluate)
            {
                ManagerStartupError = ex.Message;
                if (ManagerTraining) ManagerTraining.enabled = false;
            }
            StopWithMessage(ex.Message);
        }
    }

    void SetRandomGoal()
    {
        int seed = Guid.NewGuid().GetHashCode();
        Vector3 start = spawn.position;
        float heading = spawn.eulerAngles.y;
        Vector3 point;
        if (runMode == RunMode.PivotOnly)
        {
            var random = new System.Random(seed);
            // Leave a degree of clearance so a sampled turn starts outside the alignment tolerance.
            float turn = Mathf.Lerp(BucketPivotTraining.AngleTolerance + 1f, BucketPivotTraining.MaxGoalDegrees,
                (float)random.NextDouble());
            if (random.Next(2) == 0) turn = -turn;
            point = start + Quaternion.Euler(0f, heading + turn, 0f) * Vector3.forward * BucketPivotTraining.GoalRadius;
        }
        else
        {
            GroundNavigationState.SampleGoal(seed, 1, start, heading, out point, out _, out _, out bool reverse);
            if (runMode == RunMode.DriveOnly && limitRandomDriveGoalToAxis)
            {
                // Keep the sampled distance when placing the target directly ahead or behind.
                float distance = Vector3.Distance(point, start);
                point = start + Quaternion.Euler(0f, heading, 0f) * Vector3.forward * (reverse ? -distance : distance);
            }
        }
        point.y = goal.position.y;
        goal.position = point;

        Camera view = Camera.main;
        if (view && view.orthographic && view.aspect > 0f)
        {
            Vector3 local = view.transform.InverseTransformPoint(point);
            float size = Mathf.Max(Mathf.Abs(local.y) + 1f, (Mathf.Abs(local.x) + 1f) / view.aspect);
            view.orthographicSize = Mathf.Max(view.orthographicSize, size);
        }
    }

    Vector3 ToGoal()
    {
        Vector3 delta = destination - rig.Chassis.position;
        delta.y = 0;
        return delta;
    }

    void FixedUpdate()
    {
        if (!rig || phase == Phase.Preview || phase == Phase.Complete || phase == Phase.Stopped) return;
        try
        {
            float dt = Time.fixedDeltaTime;
            elapsed += dt;
            if (phase == Phase.Settling)
            {
                rig.Act(BucketPivotArea.Hold, dt);
                if (elapsed >= 6f && rig.GroundedCount != 6) StopWithMessage("출발 위치에서 궤도가 모두 접지되지 않았습니다.");
                else if (elapsed >= 1.5f && rig.GroundedCount == 6) ChooseApproach();
            }
            else if (phase == Phase.Pivoting)
            {
                pivot.Tick(dt);
                if (pivot.Finished)
                {
                    if (!pivot.Success) StopWithMessage("회전 종료 · " + pivot.EndReason);
                    else if (runMode == RunMode.PivotOnly)
                    {
                        phase = Phase.Complete;
                        message = "회전 완료 · 목표 방향 정렬 및 착지";
                    }
                    else PrepareDrive();
                }
            }
            else if (phase == Phase.RaisingBucket)
            {
                // Clear the bucket using the boom drive before asking the tracks to move.
                rig.Act(BucketPivotArea.BoomLift, dt);
                clearanceTime = !rig.BucketGrounded && rig.GroundedCount == 6 ? clearanceTime + dt : 0f;
                if (elapsed >= 1.5f && clearanceTime >= .5f)
                {
                    BeginDrive();
                    lastTransition = "버킷이 지면에서 떨어지고 궤도 6곳의 접지가 확인되어 주행 정책에 제어를 넘겼습니다.";
                }
                else if (elapsed >= 8f) StopWithMessage("버킷을 들어 주행 자세를 확보하지 못했습니다.");
            }
            else if (phase == Phase.Driving)
            {
                if (drive.Tick(rig.Chassis, tracks, destination, travelYaw, dt))
                {
                    phase = Phase.Complete;
                    message = "목표 지점 정차 완료";
                    lastTransition = $"주행 정책이 제동하고 목표 {StraightDriveTraining.DistanceTolerance:F1} m 이내에서 정차 조건을 만족했습니다.";
                }
                else if (elapsed >= 35f) StopWithMessage("주행 시간 종료 · 목표 정차 조건 미충족");
            }
        }
        catch (Exception ex) { StopWithMessage(ex.Message); }
    }

    void Update()
    {
        if (changedClock && ManagerTraining && (ManagerTraining.Finished || ManagerTraining.Error != null))
            RestoreClock();
    }

    void OnDisable() => RestoreClock();

    void RestoreClock()
    {
        if (!changedClock) return;
        Time.timeScale = previousScale;
        Time.maximumDeltaTime = previousMaximumDelta;
        changedClock = false;
    }

    void ChooseApproach()
    {
        Vector3 delta = ToGoal();
        float bearing = Mathf.Atan2(delta.x, delta.z) * Mathf.Rad2Deg;
        float offset = Mathf.DeltaAngle(rig.Heading, bearing);
        if (runMode == RunMode.DriveOnly)
        {
            travelYaw = spawn.eulerAngles.y;
            approach = $"주행 목표 거리 {delta.magnitude:F2} m · 시작 차체 기준 방위 {offset:+0.0;-0.0;0.0}°";
            BeginDrive();
            return;
        }

        if (runMode == RunMode.PivotOnly && delta.sqrMagnitude < .0001f)
        {
            StopWithMessage("회전 방향을 정할 수 있도록 Goal을 출발점에서 떨어뜨려 놓으세요.");
            return;
        }
        // Only the combined demo can substitute reversing for a larger turn.
        bool approachBackwards = runMode == RunMode.Combined && Mathf.Abs(offset) > 90f;
        travelYaw = approachBackwards ? Mathf.DeltaAngle(0f, bearing + 180f) : bearing;
        float yawError = Mathf.Abs(Mathf.DeltaAngle(rig.Heading, travelYaw));
        string direction = approachBackwards ? "후진" : "전진";
        approach = $"{direction} 접근 · 처음 차체와 목적지 방향의 차이 {offset:F1}° · 정렬할 각도 {yawError:F1}°";
        if (runMode == RunMode.PivotOnly)
        {
            approach = $"하부 차체의 목표 회전각 {offset:+0.0;-0.0;0.0}°";
            if (yawError <= BucketPivotTraining.AngleTolerance)
            {
                phase = Phase.Complete;
                message = "이미 목표 방향에 정렬됨";
                return;
            }
        }
        else if (delta.magnitude <= StraightDriveTraining.DistanceTolerance ||
            yawError <= BucketPivotTraining.AngleTolerance)
        {
            lastTransition = delta.magnitude <= StraightDriveTraining.DistanceTolerance
                ? "이미 목표 정차 범위 안에 있어 회전을 생략했습니다."
                : $"방향 오차가 {BucketPivotTraining.AngleTolerance:F0}° 이내여서 회전을 생략했습니다.";
            PrepareDrive();
            return;
        }
        phase = Phase.Pivoting;
        message = "버킷 지지 회전";
        lastTransition = $"방향 오차가 {BucketPivotTraining.AngleTolerance:F0}°를 넘어 회전 정책을 실행했습니다.";
        tracks.SetDriveTarget(0, 0);
        pivot.Begin(rig, travelYaw);
    }

    void BeginDrive()
    {
        rig.Act(BucketPivotArea.Hold, Time.fixedDeltaTime);
        drive.Reset();
        elapsed = 0f;
        phase = Phase.Driving;
        message = "전진·후진 정책 주행";
    }

    void PrepareDrive()
    {
        if (phase == Phase.Pivoting)
            lastTransition = "회전 정책이 목표 방향 정렬과 안정된 착지를 마쳤습니다.";
        rig.Act(BucketPivotArea.Hold, Time.fixedDeltaTime);
        tracks.ReleaseParkingBrake = false;
        elapsed = 0f;
        phase = Phase.RaisingBucket;
        message = "씬 제어기가 주행 전 버킷을 들어 올리는 중";
    }

    void StopWithMessage(string reason)
    {
        phase = Phase.Stopped;
        message = reason;
        if (rig) rig.Act(BucketPivotArea.Hold, Time.fixedDeltaTime);
        if (tracks)
        {
            tracks.SetDriveTarget(0, 0);
            tracks.ReleaseParkingBrake = false;
        }
        Debug.LogWarning("PivotDriveNavigation: " + reason, this);
    }

    void OnGUI()
    {
        if (Application.isBatchMode || (ManagerTraining && ManagerStartupError == null)) return;
        GUILayout.BeginArea(new Rect(12, 12, Mathf.Min(520, Screen.width - 24), Screen.height - 24));
        GUILayout.BeginVertical(GUI.skin.box);
        GUILayout.Label("ZX120 제어  |  " + message);
        string pivotState = phase == Phase.Pivoting ? "실행 · " + pivot.ActionName : pivot != null ? "대기" : "미로드";
        string driveState = phase == Phase.Driving ? "실행 · " + DriveCommand(drive.Action) : drive != null ? "대기" : "미로드";
        if (runMode != RunMode.DriveOnly)
            GUILayout.Label($"회전  [{pivotState}]   {FileLabel(pivotPolicyPath)} → 붐·암·버킷·스윙");
        if (runMode != RunMode.PivotOnly)
            GUILayout.Label($"주행  [{driveState}]   {FileLabel(drivePolicyPath)} → 좌우 궤도");
        if (approach != null) GUILayout.Label(approach);
        if (lastTransition != null) GUILayout.Label(lastTransition);
        if (rig)
        {
            string target = runMode == RunMode.PivotOnly && approach != null
                ? $"목표 방위 {travelYaw:F1}°" : $"남은 거리 {ToGoal().magnitude:F2} m";
            GUILayout.Label($"{target}   |   하부 방향 {rig.Heading:F1}°   |   궤도 접지 {rig.GroundedCount}/6");
        }
        GUILayout.EndVertical();
        GUILayout.EndArea();
    }

    static string FileLabel(string path) => string.IsNullOrWhiteSpace(path) ? "파일 미선택" : Path.GetFileName(path);

    static string DriveCommand(int action) => action switch
    {
        StraightDriveTraining.Forward => "전진",
        StraightDriveTraining.Reverse => "후진",
        _ => "제동"
    };
}
