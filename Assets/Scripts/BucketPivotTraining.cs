using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;

[DefaultExecutionOrder(-100)]
public sealed class BucketPivotTraining : MonoBehaviour
{
    public enum RunMode { Train, CheckControls, Evaluate }
    public const int MaxAreas = StraightDriveTraining.MaxAreas;
    public const int ObservationCount = 30;
    public const int CheckEpisodes = 6;
    public const float MinGoalDegrees = 1f, MaxGoalDegrees = 180f, AngleTolerance = 2f;
    internal const float GoalRadius = 10f;
    const float DecisionSeconds = .4f, HoldSeconds = .75f;
    const float AngleScale = 12f, MaxDisplacement = 2.5f;
    const float LiftRewardHeight = .20f, MaxLiftReward = .25f;
    static readonly string[] ActionNames = { "Hold", "Boom down", "Boom up", "Arm +", "Arm -", "Bucket +", "Bucket -", "Swing +", "Swing -" };

    public string Error { get; private set; }
    public string SaveDirectory { get; private set; }
    public int Completed { get; private set; }
    public int Successes { get; private set; }
    public bool Finished { get; private set; }

    sealed class Trial
    {
        public BucketPivotArea Rig;
        public Vector3 Start, Goal;
        public int Episode, Action, CheckPhase;
        public float Offset, StartHeading, LastHeading, TurnOnBucket, SignedError, LastPotential;
        public float SettleTime, Time, Hold, CheckHoldUntil, TotalReward;
        public float SinceDecision, ProximityCost, PeakMotor, FinalTurn, TraceTime;
        public float RestFrontClearance, PeakSupportedLift, PaidLiftReward;
        public bool Ready, Done, WasSupported, Success;
        public string End;
        public readonly float[] Observations = new float[ObservationCount];
    }

    // Runs the same evaluation on a vehicle that another skill can use after touchdown.
    public sealed class Playback
    {
        readonly DigOnlyPpoPolicy policy;
        readonly Trial preview = new Trial();
        Trial trial;
        float goalYaw, duration;

        public bool Finished => trial != null && trial.Done;
        public bool Success => trial != null && trial.Success;
        public string EndReason => Finished ? trial.End : null;
        public string ActionName => trial == null ? ActionNames[0] : ActionNames[trial.Action];

        public Playback(string checkpointPath)
            : this(DigOnlyPpoPolicy.LoadBucketPivot(checkpointPath, ObservationCount, BucketPivotArea.ActionCount)) { }

        internal Playback(DigOnlyPpoPolicy pretrained) { policy = pretrained; }

        internal void CopyObservations(BucketPivotArea rig, float desiredYaw, float seconds, bool includeLastPivot,
                                       float[] destination, int offset)
        {
            // 회전 직후에는 실제 누적 회전·착지 시간을, 새 회전을 고려할 때는 시작 시점의 상태를 읽는다.
            Trial state = trial;
            if (!includeLastPivot || state == null || !state.Ready)
            {
                preview.Rig = rig;
                SetPivotReference(preview, desiredYaw);
                state = preview;
            }
            // 복구 착지에서 차체가 움직였을 수 있다. 마지막 목표와 누적량은 유지하고 방향 오차는 현재 자세로 읽는다.
            state.SignedError = AngleError(rig.Chassis.position, rig.Heading, state.Goal);
            Observe(state, seconds);
            Array.Copy(state.Observations, 0, destination, offset, ObservationCount);
        }

        public void Begin(BucketPivotArea rig, float goalYaw, float episodeSeconds = 35f)
        {
            if (!rig || !float.IsFinite(goalYaw) || !float.IsFinite(episodeSeconds) || episodeSeconds <= 0f)
                throw new ArgumentException("Invalid pivot playback settings.");
            this.goalYaw = goalYaw;
            duration = episodeSeconds;
            trial = new Trial { Rig = rig };
        }

        internal void BeginAtRest(BucketPivotArea rig, float desiredYaw, float episodeSeconds)
        {
            Begin(rig, desiredYaw, episodeSeconds);
            // 상위 제어기가 정차·접지를 이미 확인했다. 다음 Tick에서 기존 회전 관측으로 추론을 시작한다.
            trial.SettleTime = 1.5f;
        }

        public void Tick(float dt)
        {
            if (trial == null || trial.Done) return;
            BucketPivotTraining.Tick(trial, null, RunMode.Evaluate, policy, duration, dt, goalYaw);
        }
    }

    Trial[] trials;
    List<DigOnlyPpoPolicy.Step>[] trajectories;
    GameObject prefab, marker;
    LineRenderer bearingLine, headingLine;
    Material lineMaterial;
    Transform inactive;
    Collider ground;
    RunMode mode;
    DigOnlyPpoPolicy policy;
    int limit, seed, active;
    float seconds;
    bool nextBatch;
    string csv, checkpoint;

    public void Configure(GameObject machinePrefab, int episodes, int areaCount, int policySeed, float episodeSeconds,
                          string inputPolicy, RunMode runMode)
    {
        if (!machinePrefab || episodes < 1 || areaCount < 1 || areaCount > MaxAreas || !float.IsFinite(episodeSeconds) || episodeSeconds < 5f)
            throw new ArgumentException("Invalid bucket pivot experiment settings.");
        prefab = machinePrefab;
        limit = episodes;
        seed = policySeed;
        seconds = episodeSeconds;
        mode = runMode;
        if (mode != RunMode.CheckControls)
        {
            if (mode == RunMode.Evaluate && string.IsNullOrEmpty(inputPolicy))
                throw new ArgumentException("Select a trained pivot-policy.bin for playback.");
            policy = string.IsNullOrEmpty(inputPolicy) ? DigOnlyPpoPolicy.CreateBucketPivot(ObservationCount, seed, BucketPivotArea.ActionCount)
                : DigOnlyPpoPolicy.LoadBucketPivot(inputPolicy, ObservationCount, BucketPivotArea.ActionCount);
            if (mode == RunMode.Train) Completed = policy.Episodes;
        }
        if (Completed >= limit) throw new ArgumentException("Episode target must exceed the checkpoint's cumulative count.");

        // All of the original 28 x 36 m-spaced origins fit on one straight-drive plate.
        ground = StraightDriveTraining.CreateFlatPlate(transform, Vector3.zero, "Flat drive area | bucket pivot");
        inactive = new GameObject("Inactive ZX120 template").transform;
        inactive.SetParent(transform, false);
        inactive.gameObject.SetActive(false);
        int count = Mathf.Min(areaCount, limit - Completed);
        trials = new Trial[count];
        trajectories = new List<DigOnlyPpoPolicy.Step>[count];
        for (int i = 0; i < count; i++) trajectories[i] = new List<DigOnlyPpoPolicy.Step>();
        if (!Application.isBatchMode) SetUpView();

        if (mode == RunMode.Train)
        {
            SaveDirectory = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "UserSettings", "PivotRuns",
                $"{DateTime.Now:yyyyMMdd-HHmmss}_seed{seed}_{Guid.NewGuid():N}"));
            Directory.CreateDirectory(SaveDirectory);
            csv = Path.Combine(SaveDirectory, "episodes.csv");
            checkpoint = Path.Combine(SaveDirectory, "pivot-policy.bin");
            File.WriteAllText(csv, "episode,area,direction,target_offset_deg,lower_turn_deg,final_error_deg,supported_turn_deg,sim_seconds,reward,success,end,peak_supported_front_lift_m,lift_reward\n");
        }
        Debug.Log($"PIVOT_START mode={mode} completed={Completed}/{limit} areas={count} seconds={seconds} output={SaveDirectory}");
        BeginBatch();
    }

    void BeginBatch()
    {
        nextBatch = false;
        active = Mathf.Min(trials.Length, limit - Completed);
        for (int i = 0; i < trials.Length; i++)
        {
            trials[i]?.Rig.Dispose();
            trials[i] = null;
            if (i >= active) continue;
            int episode = Completed + i + 1;
            var origin = new Vector3(i % 4 * 28, 0, i / 4 * 36);
            trials[i] = new Trial { Rig = BucketPivotArea.Create(prefab, inactive, transform, origin, ground),
                                    Episode = episode, Offset = TargetOffset(episode) };
            trajectories[i].Clear();
        }
    }

    float TargetOffset(int episode)
    {
        var random = new System.Random(unchecked(seed * 397 ^ episode * 7919));
        float magnitude = Mathf.Lerp(MinGoalDegrees, MaxGoalDegrees, (float)random.NextDouble());
        if (mode == RunMode.CheckControls)
            magnitude = episode <= 2 ? 12f : episode <= 4 ? MinGoalDegrees : MaxGoalDegrees;
        return (episode % 2 == 1 ? 1 : -1) * magnitude;
    }

    static float AngleError(Vector3 position, float heading, Vector3 goal)
    {
        Vector3 toGoal = goal - position;
        float bearing = Mathf.Atan2(toGoal.x, toGoal.z) * Mathf.Rad2Deg;
        return Mathf.DeltaAngle(heading, bearing);
    }

    // A signed change prevents harvesting the same angular improvement by rocking back and forth.
    static float Potential(float degrees) => Mathf.Exp(-Mathf.Abs(degrees) / AngleScale);

    static void SetPivotReference(Trial t, float? goalYaw)
    {
        t.Start = t.Rig.Chassis.position;
        t.RestFrontClearance = t.Rig.FrontClearance;
        t.StartHeading = t.LastHeading = t.Rig.Heading;
        if (goalYaw.HasValue) t.Offset = Mathf.DeltaAngle(t.StartHeading, goalYaw.Value);
        t.Goal = t.Start + Quaternion.Euler(0, t.StartHeading + t.Offset, 0) * Vector3.forward * GoalRadius;
        t.SignedError = AngleError(t.Start, t.StartHeading, t.Goal);
        t.LastPotential = Potential(t.SignedError);
    }

    void FixedUpdate()
    {
        if (trials == null || Finished || Error != null) return;
        try
        {
            if (nextBatch) BeginBatch();
            bool allDone = true;
            for (int i = 0; i < active; i++)
            {
                if (!trials[i].Done) Tick(trials[i], trajectories[i], mode, policy, seconds, Time.fixedDeltaTime);
                allDone &= trials[i].Done;
            }
            if (allDone) FinishBatch();
        }
        catch (Exception ex)
        {
            Error = ex.Message;
            Debug.LogException(ex, this);
        }
    }

    static void Tick(Trial t, List<DigOnlyPpoPolicy.Step> path, RunMode mode, DigOnlyPpoPolicy policy,
                     float seconds, float dt, float? goalYaw = null)
    {
        var rig = t.Rig;
        var chassis = rig.Chassis;
        if (!t.Ready)
        {
            t.SettleTime += dt;
            if (t.SettleTime < 1.5f || rig.GroundedCount != 6)
            {
                if (t.SettleTime > 6f) throw new InvalidOperationException($"ZX120 failed to settle on the flat plate at episode {t.Episode} ({rig.GroundedCount}/6 supports).");
                rig.Act(0, dt);
                return;
            }
            t.Ready = true;
            SetPivotReference(t, goalYaw);
            ChooseAction(t, path, mode, policy, seconds, dt);
            return;
        }

        t.Time += dt;
        t.SinceDecision += dt;
        float heading = rig.Heading;
        t.SignedError = AngleError(chassis.position, heading, t.Goal);
        float potential = Potential(t.SignedError);
        t.ProximityCost += .04f * (1f - potential) * dt;
        bool supported = rig.FrontRaised && rig.BucketGrounded;
        if (supported)
            t.PeakSupportedLift = Mathf.Max(t.PeakSupportedLift, rig.FrontClearance - t.RestFrontClearance);
        if (supported && t.WasSupported) t.TurnOnBucket += Mathf.DeltaAngle(t.LastHeading, heading);
        t.LastHeading = heading;
        t.WasSupported = supported;
        t.FinalTurn = Mathf.DeltaAngle(t.StartHeading, heading);
        t.PeakMotor = Mathf.Max(t.PeakMotor, rig.MaxTrackMotorTorque);

        Vector3 displacement = Vector3.ProjectOnPlane(chassis.position - t.Start, Vector3.up);
        Vector3 planarVelocity = Vector3.ProjectOnPlane(chassis.linearVelocity, Vector3.up);
        float direction = Mathf.Sign(t.Offset);
        bool usedBucket = direction * t.TurnOnBucket >= .5f * Mathf.Abs(t.Offset);
        bool turnedBase = direction * t.FinalTurn >= .7f * Mathf.Abs(t.Offset);
        bool groundedStop = rig.GroundedCount == 6 && !rig.BucketGrounded &&
            Mathf.Abs(chassis.angularVelocity.y * Mathf.Rad2Deg) <= 2f && planarVelocity.magnitude <= .15f;
        bool aligned = usedBucket && turnedBase && groundedStop && displacement.sqrMagnitude <= 1f &&
                       Mathf.Abs(t.SignedError) <= AngleTolerance;
        t.Hold = aligned ? t.Hold + dt : 0f;
        t.Success = t.Hold + .0001f >= HoldSeconds;
        bool unstable = chassis.transform.up.y < .65f || chassis.position.y < -.5f || displacement.sqrMagnitude > MaxDisplacement * MaxDisplacement;
        t.Done = t.Success || unstable || t.Time + .0001f >= seconds;
        t.End = t.Success ? "aligned" : unstable ? "out_of_bounds" : "timeout";
        if (mode == RunMode.CheckControls && t.Time >= t.TraceTime)
        {
            t.TraceTime += 1f;
            Debug.Log($"PIVOT_CHECK episode={t.Episode} t={t.Time:F1} error_deg={t.SignedError:F2} lower_deg={t.FinalTurn:F2} supported_deg={t.TurnOnBucket:F2} frontUp={rig.FrontRaised} bucket={rig.BucketGrounded} grounded={rig.GroundedCount} boom={rig.JointAngle(0):F1}/{rig.JointTarget(0):F1} action={ActionNames[t.Action]} phase={t.CheckPhase}");
        }
        if (!t.Done && t.SinceDecision + .0001f < DecisionSeconds)
        {
            rig.Act(t.Action, dt);
            return;
        }
        // Peak height is sampled at physics frequency. Pay each newly reached height only once per episode.
        float liftReward = MaxLiftReward * Mathf.Clamp01(t.PeakSupportedLift / LiftRewardHeight);
        float reward = 2f * (potential - t.LastPotential) - t.ProximityCost + (liftReward - t.PaidLiftReward);
        t.PaidLiftReward = liftReward;
        if (t.Success) reward += 1f;
        else if (unstable) reward -= 1f;
        t.TotalReward += reward;
        if (mode == RunMode.Train) path[path.Count - 1].Reward = reward;
        t.LastPotential = potential;
        t.ProximityCost = 0f;
        t.SinceDecision = 0f;
        if (t.Done) rig.Act(0, dt);
        else ChooseAction(t, path, mode, policy, seconds, dt);
    }

    static void ChooseAction(Trial t, List<DigOnlyPpoPolicy.Step> path, RunMode mode, DigOnlyPpoPolicy policy,
                             float seconds, float dt)
    {
        if (mode == RunMode.CheckControls) t.Action = CheckAction(t);
        else
        {
            Observe(t, seconds);
            if (mode == RunMode.Evaluate) t.Action = policy.BestAction(t.Observations);
            else
            {
                var step = policy.Decide(t.Observations);
                t.Action = step.Action;
                path.Add(step);
            }
        }
        t.Rig.Act(t.Action, dt);
    }

    // Test driver uses the same elementary actions as the policy. Only the check mode calls it.
    static int CheckAction(Trial t)
    {
        var rig = t.Rig;
        float direction = Mathf.Sign(t.Offset);
        if (t.CheckPhase == 0)
        {
            if (rig.JointTarget(0) < BucketPivotArea.PressLimit - .1f) return 1;
            if (!rig.BucketGrounded || !rig.FrontRaised) return 0;
            t.CheckPhase = 1;
        }
        if (t.CheckPhase == 1)
        {
            // The frame keeps rotating while the boom raises the bucket for touchdown.
            float stoppingAllowance = Mathf.Min(6f, .58f * Mathf.Abs(t.Offset));
            if (direction * t.SignedError > stoppingAllowance) return direction > 0 ? 7 : 8;
            t.CheckPhase = 2;
            t.CheckHoldUntil = t.Time + 1.2f;
        }
        if (t.CheckPhase == 2 && t.Time < t.CheckHoldUntil) return 0;
        t.CheckPhase = 3;
        return rig.JointTarget(0) > BucketPivotArea.StartBoom ? 2 : 0;
    }

    // Manual navigation keeps a reference until the operator moves the target.
    // It only tracks motion; no episode, reward, policy or replay is started.
    internal sealed class WorksitePivotObservations
    {
        readonly Trial state = new();
        float referenceYaw;

        public void Begin(BucketPivotArea rig, float heading, Vector3? actualGoal = null)
        {
            referenceYaw = heading;
            state.Rig = rig;
            state.Time = state.TurnOnBucket = state.FinalTurn = state.Hold = 0;
            state.WasSupported = false;
            SetPivotReference(state, heading);
            if (actualGoal.HasValue)
            {
                state.Goal = actualGoal.Value;
            }
            state.SignedError = Mathf.DeltaAngle(rig.Heading, referenceYaw);
        }

        public void Tick(float dt)
        {
            var rig = state.Rig;
            var body = rig.Chassis;
            state.Time += dt;
            // Target distance stays live. Track translation cannot count as a change in chassis orientation.
            state.SignedError = Mathf.DeltaAngle(rig.Heading, referenceYaw);
            bool supported = rig.FrontRaised && rig.BucketGrounded;
            if (supported && state.WasSupported)
                state.TurnOnBucket += Mathf.DeltaAngle(state.LastHeading, rig.Heading);
            state.LastHeading = rig.Heading;
            state.WasSupported = supported;
            state.FinalTurn = Mathf.DeltaAngle(state.StartHeading, rig.Heading);
            bool aligned = Mathf.Abs(state.SignedError) <= AngleTolerance &&
                Mathf.Sign(state.Offset) * state.TurnOnBucket >= .5f * Mathf.Abs(state.Offset) &&
                Mathf.Sign(state.Offset) * state.FinalTurn >= .7f * Mathf.Abs(state.Offset) &&
                rig.GroundedCount == 6 && !rig.BucketGrounded &&
                Mathf.Abs(body.angularVelocity.y * Mathf.Rad2Deg) <= 2f &&
                Vector3.ProjectOnPlane(body.position - state.Start, Vector3.up).sqrMagnitude <= 1f &&
                Vector3.ProjectOnPlane(body.linearVelocity, Vector3.up).magnitude <= .15f;
            state.Hold = aligned ? state.Hold + dt : 0f;
        }

        public void Copy(float[] destination, int offset)
        {
            Observe(state, PivotDriveManagerArea.PivotSeconds);
            Array.Copy(state.Observations, 0, destination, offset, ObservationCount);
        }
    }

    static void Observe(Trial t, float seconds)
    {
        var rig = t.Rig;
        var body = rig.Chassis;
        var v = Quaternion.Inverse(body.rotation) * body.linearVelocity;
        var up = Quaternion.Inverse(body.rotation) * Vector3.up;
        var x = t.Observations;
        float radians = t.SignedError * Mathf.Deg2Rad;
        x[0] = Mathf.Clamp(3f * Mathf.Sin(radians), -1f, 1f);
        x[1] = Mathf.Cos(radians);
        x[2] = Vector3.ProjectOnPlane(t.Goal - body.position, Vector3.up).magnitude / GoalRadius;
        x[3] = Mathf.Clamp(body.angularVelocity.y, -1, 1);
        x[4] = Mathf.Clamp(v.x, -1, 1);
        x[5] = Mathf.Clamp(v.z, -1, 1);
        x[6] = up.x;
        x[7] = up.z;
        x[8] = rig.GroundedCount / 6f;
        x[9] = rig.BucketGrounded ? 1 : 0;
        x[10] = rig.FrontRaised ? 1 : 0;
        x[11] = Mathf.Clamp(rig.FrontClearance, -1, 1);
        x[12] = Mathf.Clamp01(t.Time / seconds);
        x[13] = Mathf.Clamp(t.TurnOnBucket * Mathf.Sign(t.Offset) / Mathf.Max(.0001f, Mathf.Abs(t.Offset)), -1, 1);
        x[14] = Mathf.Clamp01(t.Hold / HoldSeconds);
        for (int i = 0; i < 4; i++)
        {
            x[15 + i] = Mathf.DeltaAngle(0, rig.JointAngle(i)) / 180f;
            x[19 + i] = Mathf.Clamp(rig.JointVelocity(i) / 30f, -1, 1);
            x[23 + i] = Mathf.Clamp(Mathf.DeltaAngle(rig.JointAngle(i), rig.JointTarget(i)) / 45f, -1, 1);
        }
        x[27] = Mathf.Clamp(t.FinalTurn / MaxGoalDegrees, -2, 2);
        x[28] = t.Offset / MaxGoalDegrees;
        x[29] = Vector3.ProjectOnPlane(body.position - t.Start, Vector3.up).magnitude / MaxDisplacement;
    }

    void FinishBatch()
    {
        if (mode == RunMode.Train) policy.Train(trajectories, active);
        var rows = new StringBuilder();
        for (int i = 0; i < active; i++)
        {
            var t = trials[i];
            if (mode == RunMode.CheckControls && t.PeakMotor > .01f)
                throw new InvalidOperationException($"Track motor torque was applied during bucket pivot check {t.Episode}.");
            if (t.Success) Successes++;
            string side = t.Offset > 0 ? "right" : "left";
            rows.AppendFormat(CultureInfo.InvariantCulture, "{0},{1},{2},{3:F3},{4:F3},{5:F3},{6:F3},{7:F2},{8:F6},{9},{10},{11:F3},{12:F6}\n",
                t.Episode, i + 1, side, t.Offset, t.FinalTurn, Mathf.Abs(t.SignedError), t.TurnOnBucket, t.Time, t.TotalReward, t.Success ? 1 : 0, t.End, t.PeakSupportedLift, t.PaidLiftReward);
            Debug.Log($"PIVOT_EPISODE episode={t.Episode}/{limit} side={side} offset_deg={t.Offset:F2} lower_deg={t.FinalTurn:F2} error_deg={Mathf.Abs(t.SignedError):F2} supported_turn_deg={t.TurnOnBucket:F2} track_motor_nm={t.PeakMotor:F2} peak_lift_m={t.PeakSupportedLift:F3} lift_reward={t.PaidLiftReward:F3} reward={t.TotalReward:F3} end={t.End}");
        }
        if (mode == RunMode.Train)
        {
            File.AppendAllText(csv, rows.ToString());
            policy.Save(checkpoint);
        }
        Completed += active;
        Finished = Completed >= limit;
        nextBatch = !Finished;
        if (Finished) Debug.Log($"PIVOT_RESULT mode={mode} completed={Completed} success={Successes} output={SaveDirectory}");
    }

    void SetUpView()
    {
        if (Camera.main)
        {
            Camera.main.transform.position = new Vector3(10, 12, -8);
            Camera.main.transform.LookAt(Vector3.forward * 3);
        }
        marker = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
        marker.name = "Target point";
        marker.transform.SetParent(transform);
        marker.transform.localScale = new Vector3(.8f, .075f, .8f);
        marker.GetComponent<Collider>().enabled = false;
        lineMaterial = new Material(Shader.Find("Sprites/Default"));
        bearingLine = MakeLine("Direction to target", new Color(.95f, .65f, .05f));
        headingLine = MakeLine("Track heading", Color.cyan);
    }

    LineRenderer MakeLine(string name, Color color)
    {
        var obj = new GameObject(name);
        obj.transform.SetParent(transform);
        var line = obj.AddComponent<LineRenderer>();
        line.sharedMaterial = lineMaterial;
        line.positionCount = 2;
        line.startColor = line.endColor = color;
        line.startWidth = line.endWidth = .06f;
        return line;
    }

    void LateUpdate()
    {
        if (!marker || trials == null || trials[0] == null || !trials[0].Ready) return;
        var t = trials[0];
        marker.transform.position = new Vector3(t.Goal.x, .075f, t.Goal.z);
        var origin = t.Rig.Chassis.position;
        origin.y = .25f;
        bearingLine.SetPosition(0, origin);
        bearingLine.SetPosition(1, new Vector3(t.Goal.x, .25f, t.Goal.z));
        headingLine.SetPosition(0, origin + Vector3.up * .08f);
        headingLine.SetPosition(1, origin + Vector3.up * .08f + Quaternion.Euler(0, t.Rig.Heading, 0) * Vector3.forward * 5);
    }

    void OnDestroy() { if (lineMaterial) Destroy(lineMaterial); }

    void OnGUI()
    {
        if (Application.isBatchMode || trials == null || trials[0] == null) return;
        var t = trials[0];
        GUILayout.BeginArea(new Rect(12, 12, 410, 140), GUI.skin.box);
        GUILayout.Label($"Bucket pivot PPO | {mode} | completed {Completed}/{limit} | successes {Successes}");
        if (Error != null) GUILayout.Label(Error);
        else if (t.Ready)
        {
            GUILayout.Label($"Goal offset {t.Offset:+0.0;-0.0}° | bearing error {t.SignedError:+0.0;-0.0;0}°");
            GUILayout.Label($"Lower body turn {t.FinalTurn:+0.0;-0.0;0}° | action: {ActionNames[t.Action]}");
            GUILayout.Label($"Track contacts {t.Rig.GroundedCount}/6 | bucket contact {t.Rig.BucketGrounded}");
            GUILayout.Label($"Peak supported lift {t.PeakSupportedLift * 100f:F0} cm | lift reward {t.PaidLiftReward:F3}/{MaxLiftReward:F2}");
            GUILayout.Label("Gold: target bearing  |  Cyan: track heading");
        }
        GUILayout.EndArea();
    }
}
