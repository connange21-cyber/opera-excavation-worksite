using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using UnityEngine;

[DefaultExecutionOrder(-100)]
public sealed class StraightDriveTraining : MonoBehaviour
{
    public const int ObservationCount = 8, ActionCount = 3, MaxAreas = 16;
    public const int Brake = 0, Forward = 1, Reverse = 2;
    public const float DecisionSeconds = .2f, TargetSpeed = .6f;
    public const float DistanceTolerance = .2f, SpeedTolerance = .1f, StoppedSeconds = .5f;
    const float ParkingHoldReward = .05f;
    static readonly string[] Actions = { "Brake", "Forward", "Reverse" };
    static readonly float[] StartAngles = { -46f, 114f, 46f, 0f };
    internal static float StartAngle(int joint) => StartAngles[joint];

    public enum RunMode { Train, CheckControls, Evaluate }
    public string Error { get; private set; }
    public string SaveDirectory { get; private set; }
    public bool Finished { get; private set; }
    public int Completed { get; private set; }
    public int Successes { get; private set; }
    public int ForwardSuccesses { get; private set; }
    public int ReverseSuccesses { get; private set; }

    sealed class Area
    {
        public Vector3 Origin, Goal;
        public GameObject Marker;
        public Rigidbody Chassis;
        public DiffDriveController Drive;
        public readonly float[] Observation = new float[ObservationCount];
        public float InitialDistance, LastDistance, Distance, Elapsed, Settling, UntilDecision, Stopped, Reward;
        public float BestStopSeconds, PaidHoldReward;
        public int Action, Episode;
        public bool HasGoal, Finished, Success;
    }

    GameObject prefab;
    Transform inactive;
    Area[] areas;
    List<DigOnlyPpoPolicy.Step>[] trajectories;
    DigOnlyPpoPolicy policy;
    RunMode mode;
    int limit, seed, active;
    float duration;
    bool startBatch;
    string csv, checkpoint;
    int initialEpisode;

    public void Configure(GameObject machinePrefab, int episodes, int areaCount, int policySeed,
                          float seconds, string inputPolicy, RunMode runMode)
    {
        if (!machinePrefab || episodes < 1 || areaCount < 1 || areaCount > MaxAreas || seconds < 5f)
            throw new ArgumentException("Invalid straight-drive training settings.");
        prefab = machinePrefab;
        limit = episodes;
        duration = seconds;
        seed = policySeed;
        mode = runMode;
        policy = inputPolicy == null ? new DigOnlyPpoPolicy(ObservationCount, seed, ActionCount)
                                     : DigOnlyPpoPolicy.Load(inputPolicy, ObservationCount, ActionCount);
        initialEpisode = mode == RunMode.Train ? policy.Episodes : 0;
        Completed = initialEpisode;
        if (Completed >= limit) throw new ArgumentException("The episode target must exceed the checkpoint's episode count.");

        var template = new GameObject("Inactive drive template");
        inactive = template.transform;
        inactive.SetParent(transform);
        template.SetActive(false);
        int count = Mathf.Min(areaCount, limit - Completed);
        areas = new Area[count];
        trajectories = new List<DigOnlyPpoPolicy.Step>[count];
        for (int i = 0; i < count; i++)
        {
            Vector3 origin = new Vector3(i % 4 * 28, 0, i / 4 * 36);
            CreateFlatPlate(transform, origin, $"Flat drive area {i + 1}");
            areas[i] = new Area { Origin = origin };
            trajectories[i] = new List<DigOnlyPpoPolicy.Step>();
        }
        if (!Application.isBatchMode)
        {
            var camera = Camera.main;
            if (camera)
            {
                camera.transform.position = new Vector3(12, 9, 9);
                camera.transform.LookAt(Vector3.zero);
            }
            var marker = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
            marker.name = "Target stop";
            marker.transform.SetParent(transform);
            marker.transform.localScale = new Vector3(.55f, .025f, .55f);
            marker.GetComponent<Collider>().enabled = false;
            areas[0].Marker = marker;
        }

        if (mode == RunMode.Train)
        {
            SaveDirectory = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "UserSettings", "DriveRuns",
                $"{DateTime.Now:yyyyMMdd-HHmmss}_seed{seed}_{Guid.NewGuid():N}"));
            Directory.CreateDirectory(SaveDirectory);
            csv = Path.Combine(SaveDirectory, "episodes.csv");
            checkpoint = Path.Combine(SaveDirectory, "drive-policy.bin");
            File.WriteAllText(csv, "episode,area,direction,target_m,final_error_m,sim_seconds,reward,success\n");
        }
        Debug.Log($"DRIVE_START completed={Completed}/{limit} mode={mode} areas={count} seconds={duration}" +
                  (SaveDirectory == null ? "" : $" output={SaveDirectory}"));
        BeginBatch();
    }

    public static Collider CreateFlatPlate(Transform parent, Vector3 origin, string name)
    {
        var plate = GameObject.CreatePrimitive(PrimitiveType.Cube);
        plate.name = name;
        plate.transform.SetParent(parent);
        plate.transform.position = origin + Vector3.down * .25f;
        plate.transform.localScale = new Vector3(1000, .5f, 500);
        return plate.GetComponent<Collider>();
    }

    void BeginBatch()
    {
        startBatch = false;
        active = Mathf.Min(areas.Length, limit - Completed);
        for (int i = 0; i < areas.Length; i++)
        {
            Area area = areas[i];
            if (area.Chassis)
            {
                area.Chassis.gameObject.SetActive(false);
                Destroy(area.Chassis.gameObject);
            }
            if (i >= active) continue;
            var machine = Instantiate(prefab, inactive);
            area.Chassis = machine.GetComponent<Rigidbody>();
            area.Drive = machine.GetComponent<DiffDriveController>();
            if (!area.Chassis || !area.Drive) throw new InvalidOperationException("The ZX120 chassis and track controller are required.");
            foreach (var script in machine.GetComponentsInChildren<MonoBehaviour>(true))
                if (script && script != area.Drive && !(script is TrackGroundGrip || script is CustomCollisionZX120 ||
                    script is IKFix || script.GetType().Namespace == "UnityEngine.Animations.Rigging"))
                    script.enabled = false;
            area.Drive.LocalControl = true;
            area.Chassis.constraints |= RigidbodyConstraints.FreezeRotationY;
            machine.transform.SetPositionAndRotation(area.Origin + Vector3.up * .08f, Quaternion.identity);
            var root = machine.transform.Find("base_link").GetComponent<ArticulationBody>();
            var swing = root.transform.Find("body_link");
            var boom = swing.Find("boom_link");
            var arm = boom.Find("arm_link");
            var joints = new[] { boom, arm, arm.Find("bucket_link"), swing };
            machine.transform.SetParent(transform, true);
            root.immovable = false;
            var offsets = new List<int>();
            var angles = new List<float>();
            root.GetDofStartIndices(offsets);
            root.GetJointPositions(angles);
            for (int j = 0; j < joints.Length; j++)
            {
                var joint = joints[j].GetComponent<ArticulationBody>();
                var drive = joint.xDrive;
                drive.target = StartAngles[j];
                drive.targetVelocity = 0f;
                joint.xDrive = drive;
                angles[offsets[joint.index]] = StartAngles[j] * Mathf.Deg2Rad;
            }
            root.SetJointPositions(angles);

            area.Episode = Completed + i + 1;
            area.Settling = 1f;
            area.HasGoal = area.Finished = area.Success = false;
            area.Elapsed = area.UntilDecision = area.Stopped = area.Reward = 0;
            area.BestStopSeconds = area.PaidHoldReward = 0f;
            area.Action = Brake;
            trajectories[i].Clear();
        }
    }

    public static void Observe(Rigidbody chassis, Vector3 goal, float goalYaw, int previousAction, float[] values)
    {
        Vector3 relative = Quaternion.Inverse(chassis.rotation) * (goal - chassis.position);
        Vector3 velocity = Quaternion.Inverse(chassis.rotation) * chassis.linearVelocity;
        float yaw = Mathf.DeltaAngle(chassis.rotation.eulerAngles.y, goalYaw) * Mathf.Deg2Rad;
        values[0] = relative.z / 4f;
        values[1] = relative.x / 4f;
        values[2] = Mathf.Sin(yaw);
        values[3] = Mathf.Cos(yaw);
        values[4] = velocity.z / TargetSpeed;
        values[5] = velocity.x / TargetSpeed;
        values[6] = chassis.angularVelocity.y;
        values[7] = previousAction == Forward ? 1 : previousAction == Reverse ? -1 : 0;
    }

    float TargetOffset(int episode)
    {
        int direction = episode % 2 == 1 ? 1 : -1;
        if (mode == RunMode.CheckControls) return direction * 3f;
        var random = new System.Random(unchecked(seed * 397 ^ episode * 7919));
        return direction * (3f + (float)random.NextDouble() * 7f);
    }

    void FixedUpdate()
    {
        if (areas == null || Finished || Error != null) return;
        try
        {
            if (startBatch) BeginBatch();
            bool allFinished = true;
            for (int i = 0; i < active; i++)
            {
                if (!areas[i].Finished) Tick(areas[i], trajectories[i]);
                allFinished &= areas[i].Finished;
            }
            if (allFinished) CompleteBatch();
        }
        catch (Exception error)
        {
            Error = error.Message;
            Debug.LogException(error, this);
        }
    }

    void Tick(Area area, List<DigOnlyPpoPolicy.Step> trajectory)
    {
        float dt = Time.fixedDeltaTime;
        if (area.Settling > 0f) { area.Settling -= dt; return; }
        if (!area.HasGoal)
        {
            area.HasGoal = true;
            float offset = TargetOffset(area.Episode);
            area.Goal = area.Chassis.position + Vector3.forward * offset;
            area.InitialDistance = area.LastDistance = Mathf.Abs(offset);
            if (area.Marker) area.Marker.transform.position = new Vector3(area.Goal.x, .025f, area.Goal.z);
        }
        area.Elapsed += dt;
        area.UntilDecision -= dt;
        Vector3 error = area.Goal - area.Chassis.position;
        area.Distance = new Vector2(error.x, error.z).magnitude;
        Vector3 velocity = area.Chassis.linearVelocity;
        bool stopped = area.Action == Brake && area.Distance <= DistanceTolerance &&
                       new Vector2(velocity.x, velocity.z).sqrMagnitude <= SpeedTolerance * SpeedTolerance;
        area.Stopped = stopped ? area.Stopped + dt : 0f;
        area.BestStopSeconds = Mathf.Max(area.BestStopSeconds, area.Stopped);
        area.Success = area.Stopped + .0001f >= StoppedSeconds;
        bool offTrack = area.Chassis.position.y < -.5f || Mathf.Abs(area.Chassis.position.z - area.Origin.z) > 10f;
        area.Finished = area.Success || offTrack || area.Elapsed + .0001f >= duration;
        if (!area.Finished && area.UntilDecision > .0001f) return;

        float reward = (area.LastDistance - area.Distance) / area.InitialDistance;
        // Credit only the new portion of the episode's longest continuous stop.
        float holdReward = ParkingHoldReward * Mathf.Clamp01(area.BestStopSeconds / StoppedSeconds);
        reward += holdReward - area.PaidHoldReward;
        area.PaidHoldReward = holdReward;
        if (area.Success) reward += 1f;
        else if (offTrack) reward -= 1f;
        area.LastDistance = area.Distance;
        area.Reward += reward;
        if (trajectory.Count > 0) trajectory[trajectory.Count - 1].Reward = reward;
        if (area.Finished)
        {
            area.Drive.SetDriveTarget(0, 0);
            return;
        }

        Observe(area.Chassis, area.Goal, 0, area.Action, area.Observation);
        if (mode == RunMode.CheckControls)
            area.Action = area.Distance < .15f ? Brake : error.z > 0 ? Forward : Reverse;
        else if (mode == RunMode.Evaluate)
            area.Action = policy.BestAction(area.Observation);
        else
        {
            var step = policy.Decide(area.Observation);
            trajectory.Add(step);
            area.Action = step.Action;
        }
        float target = area.Action == Forward ? TargetSpeed : area.Action == Reverse ? -TargetSpeed : 0f;
        area.Drive.SetDriveTarget(target, 0);
        area.UntilDecision = DecisionSeconds;
    }

    void CompleteBatch()
    {
        if (mode == RunMode.Train) policy.Train(trajectories, active);
        var rows = new System.Text.StringBuilder();
        for (int i = 0; i < active; i++)
        {
            Area area = areas[i];
            bool forward = area.Episode % 2 == 1;
            if (area.Success)
            {
                Successes++;
                if (forward) ForwardSuccesses++;
                else ReverseSuccesses++;
            }
            string direction = forward ? "forward" : "reverse";
            rows.AppendFormat(CultureInfo.InvariantCulture, "{0},{1},{2},{3:F4},{4:F4},{5:F3},{6:F6},{7}\n",
                area.Episode, i + 1, direction, area.InitialDistance, area.Distance, area.Elapsed, area.Reward, area.Success ? 1 : 0);
            Debug.Log($"DRIVE_EPISODE episode={area.Episode}/{limit} direction={direction} success={area.Success} error_m={area.Distance:F3} reward={area.Reward:F3}");
        }
        if (mode == RunMode.Train)
        {
            File.AppendAllText(csv, rows.ToString());
            policy.Save(checkpoint);
        }
        Completed += active;
        Finished = Completed >= limit;
        if (Finished)
            Debug.Log($"DRIVE_RESULT mode={mode} completed={Completed - initialEpisode} success={Successes} forward={ForwardSuccesses} reverse={ReverseSuccesses}");
        startBatch = !Finished;
    }

    void OnGUI()
    {
        if (Application.isBatchMode || areas == null) return;
        Area first = areas[0];
        GUILayout.BeginArea(new Rect(12, 12, 365, 115), GUI.skin.box);
        GUILayout.Label($"ZX120 | Straight-drive PPO | {mode}");
        GUILayout.Label(Error ?? $"Completed {Completed}/{limit} | Parked {Successes}");
        if (first.HasGoal)
            GUILayout.Label($"Goal {(first.Episode % 2 == 1 ? "ahead" : "behind")} | {first.Distance:F2} m | {Actions[first.Action]}");
        GUILayout.EndArea();
    }
}
