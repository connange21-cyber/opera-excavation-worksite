using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;

[DefaultExecutionOrder(-100)]
public sealed class GroundNavigationTraining : MonoBehaviour
{
    const int CheckpointInterval = 1000;
    // 0 is brake/hold, 1–8 are the bucket-pivot primitives, 9–10 drive both tracks.
    const int Forward = BucketPivotArea.ActionCount, Reverse = Forward + 1, ActionCount = Reverse + 1;
    static readonly string[] Labels = { "Brake / hold", "Boom down", "Boom up", "Arm +", "Arm -",
        "Bucket +", "Bucket -", "Swing +", "Swing -", "Forward", "Reverse" };

    public bool Finished { get; private set; }
    public string Error { get; private set; }
    public string SaveDirectory { get; private set; }
    public int Completed { get; private set; }
    public int Successes { get; private set; }

    sealed class Area
    {
        public BucketPivotArea Rig;
        public DiffDriveController Tracks;
        public GroundNavigationReward Score;
        public readonly float[] State = new float[GroundNavigationState.Count];
        public float Settling, SinceDecision;
        public int Episode, Action;
        public bool ReverseGoal;
        public float TargetBearing => Mathf.DeltaAngle(0f, Score.Offset + (ReverseGoal ? 180f : 0f));
    }

    Area[] areas;
    List<DigOnlyPpoPolicy.Step>[] paths;
    DigOnlyPpoPolicy policy;
    Transform inactive;
    Collider ground;
    GameObject prefab, marker;
    int target, seed, active;
    float duration;
    bool evaluate, samplePreview, newBatch;
    string csv, checkpoint;

    public void Configure(GameObject machinePrefab, int episodes, int areaCount, int seed,
        float seconds, string inputPolicy, bool evaluate, Collider sceneGround = null)
    {
        if (!machinePrefab || episodes < 1 || areaCount < 1 || areaCount > StraightDriveTraining.MaxAreas ||
            !float.IsFinite(seconds) || seconds < 5f) throw new ArgumentException("Invalid ground navigation settings.");
        prefab = machinePrefab;
        target = episodes;
        this.seed = seed;
        duration = seconds;
        this.evaluate = evaluate;
        samplePreview = evaluate && string.IsNullOrEmpty(inputPolicy);
        policy = string.IsNullOrEmpty(inputPolicy)
            ? DigOnlyPpoPolicy.CreateGroundNavigation(GroundNavigationState.Count, seed, ActionCount)
            : DigOnlyPpoPolicy.LoadGroundNavigation(inputPolicy, GroundNavigationState.Count, ActionCount);
        Completed = evaluate ? 0 : policy.Episodes;
        if (Completed >= target) throw new ArgumentException("Episode target must exceed the checkpoint episode count.");
        ground = sceneGround ? sceneGround : StraightDriveTraining.CreateFlatPlate(transform, Vector3.zero, "Flat navigation plate");
        inactive = new GameObject("Inactive ZX120 template").transform;
        inactive.SetParent(transform, false);
        inactive.gameObject.SetActive(false);
        int count = Mathf.Min(areaCount, target - Completed);
        areas = new Area[count];
        paths = new List<DigOnlyPpoPolicy.Step>[count];
        for (int i = 0; i < count; i++) paths[i] = new List<DigOnlyPpoPolicy.Step>();
        if (!Application.isBatchMode) SetUpView();
        if (!evaluate)
        {
            SaveDirectory = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "UserSettings", "GroundNavigationRuns",
                $"{DateTime.Now:yyyyMMdd-HHmmss}_seed{seed}_{Guid.NewGuid():N}"));
            Directory.CreateDirectory(SaveDirectory);
            csv = Path.Combine(SaveDirectory, "episodes.csv");
            checkpoint = Path.Combine(SaveDirectory, "navigation-policy.bin");
            File.WriteAllText(csv, "episode,area,approach,target_offset_deg,target_distance_m,final_distance_m," +
                "lower_turn_deg,supported_turn_deg,peak_supported_lift_m,pivot_complete,drive_reward,pivot_reward,reward,success,sim_seconds,end_reason,target_bearing_deg\n");
        }
        Debug.Log($"NAV_START completed={Completed}/{target} evaluate={evaluate} areas={count} state={GroundNavigationState.Count} actions={ActionCount} output={SaveDirectory}");
        BeginBatch();
    }

    void BeginBatch()
    {
        active = Mathf.Min(areas.Length, target - Completed);
        // PPO updates once per batch, so the batch must end exactly on the snapshot episode.
        if (!evaluate) active = Mathf.Min(active, CheckpointInterval - Completed % CheckpointInterval);
        newBatch = false;
        for (int i = 0; i < areas.Length; i++)
        {
            areas[i]?.Rig.Dispose();
            areas[i] = null;
            if (i >= active) continue;
            // Neighbours can now travel diagonally with their boom extended.
            var origin = new Vector3(i % 4 * 48f, ground.bounds.max.y, i / 4 * 48f);
            var rig = BucketPivotArea.Create(prefab, inactive, transform, origin, ground);
            areas[i] = new Area { Rig = rig, Tracks = rig.Chassis.GetComponent<DiffDriveController>(), Episode = Completed + i + 1 };
            paths[i].Clear();
        }
    }

    void FixedUpdate()
    {
        if (areas == null || Finished || Error != null) return;
        try
        {
            if (newBatch) BeginBatch();
            bool allDone = true;
            for (int i = 0; i < active; i++)
            {
                var area = areas[i];
                if (area.Score == null || !area.Score.Done) Tick(area, paths[i], Time.fixedDeltaTime);
                allDone &= area.Score != null && area.Score.Done;
            }
            if (allDone) FinishBatch();
        }
        catch (Exception ex)
        {
            Error = ex.Message;
            Debug.LogException(ex, this);
        }
    }

    void Tick(Area a, List<DigOnlyPpoPolicy.Step> path, float dt)
    {
        if (a.Score == null)
        {
            a.Settling += dt;
            if (a.Settling < 1.5f || a.Rig.GroundedCount != 6)
            {
                if (a.Settling > 6f) throw new InvalidOperationException($"ZX120 failed to settle at episode {a.Episode} ({a.Rig.GroundedCount}/6 contacts).");
                Apply(a, dt);
                return;
            }
            GroundNavigationState.SampleGoal(seed, a.Episode, a.Rig.Chassis.position, a.Rig.Heading,
                out var goal, out float yaw, out _, out a.ReverseGoal);
            a.Score = new GroundNavigationReward(a.Rig, goal, yaw, duration);
            if (marker && a == areas[0])
                marker.transform.SetPositionAndRotation(new Vector3(goal.x, ground.bounds.max.y + .05f, goal.z), Quaternion.Euler(0f, yaw, 0f));
            Decide(a, path);
        }
        else
        {
            float deltaReward = a.Score.Tick(dt, a.Action == BucketPivotArea.Hold);
            if (!evaluate) path[path.Count - 1].Reward += deltaReward;
            if (a.Score.Done)
            {
                a.Action = BucketPivotArea.Hold;
                Apply(a, dt);
                return;
            }
            a.SinceDecision += dt;
            if (a.SinceDecision + .0001f >= StraightDriveTraining.DecisionSeconds) Decide(a, path);
        }
        Apply(a, dt);
    }

    void Decide(Area a, List<DigOnlyPpoPolicy.Step> path)
    {
        int previousDrive = a.Action == Forward ? StraightDriveTraining.Forward
            : a.Action == Reverse ? StraightDriveTraining.Reverse : StraightDriveTraining.Brake;
        GroundNavigationState.Observe(a.Rig, a.Score, previousDrive, a.State);
        if (evaluate) a.Action = samplePreview ? policy.SampleForPlayback(a.State) : policy.BestAction(a.State);
        else
        {
            var step = policy.Decide(a.State);
            path.Add(step);
            a.Action = step.Action;
        }
        a.SinceDecision = 0f;
    }

    static void Apply(Area a, float dt)
    {
        a.Rig.Act(a.Action < Forward ? a.Action : BucketPivotArea.Hold, dt);
        float speed = a.Action == Forward ? StraightDriveTraining.TargetSpeed :
            a.Action == Reverse ? -StraightDriveTraining.TargetSpeed : 0f;
        a.Tracks.SetDriveTarget(speed, 0f);
    }

    void FinishBatch()
    {
        if (!evaluate) policy.Train(paths, active);
        var rows = new StringBuilder();
        for (int i = 0; i < active; i++)
        {
            var a = areas[i];
            var s = a.Score;
            if (s.Success) Successes++;
            float reward = s.DriveReward + s.PivotReward;
            string approach = a.ReverseGoal ? "reverse" : "forward";
            rows.AppendFormat(CultureInfo.InvariantCulture, "{0},{1},{2},{3:F3},{4:F4},{5:F4},{6:F3},{7:F3},{8:F4},{9},{10:F6},{11:F6},{12:F6},{13},{14:F2},{15},{16:F3}\n",
                a.Episode, i + 1, approach, s.Offset, s.InitialDistance, s.Distance, s.FinalTurn, s.TurnOnBucket, s.PeakSupportedLift,
                s.PivotComplete ? 1 : 0, s.DriveReward, s.PivotReward, reward, s.Success ? 1 : 0, s.Elapsed, s.EndReason, a.TargetBearing);
            Debug.Log($"NAV_EPISODE episode={a.Episode}/{target} approach={approach} bearing={a.TargetBearing:F1} offset={s.Offset:F1} drive={s.DriveReward:F3} pivot={s.PivotReward:F3} reward={reward:F3} end={s.EndReason}");
        }
        if (!evaluate)
        {
            File.AppendAllText(csv, rows.ToString());
            if (policy.Episodes % CheckpointInterval == 0) SaveMilestone();
            policy.Save(checkpoint);
        }
        Completed += active;
        Finished = Completed >= target;
        newBatch = !Finished;
        if (Finished) Debug.Log($"NAV_RESULT completed={Completed} successes={Successes} output={SaveDirectory}");
    }

    void SaveMilestone()
    {
        string directory = Path.Combine(SaveDirectory, "checkpoints", $"episode-{policy.Episodes:D6}");
        string staging = directory + ".tmp-" + Guid.NewGuid().ToString("N");
        Directory.CreateDirectory(staging);
        try
        {
            File.Copy(csv, Path.Combine(staging, "episodes.csv"));
            policy.Save(Path.Combine(staging, "navigation-policy.bin"));
            Directory.Move(staging, directory);
        }
        finally
        {
            if (Directory.Exists(staging)) Directory.Delete(staging, true);
        }
        Debug.Log($"NAV_CHECKPOINT episode={policy.Episodes} path={directory}");
    }

    void SetUpView()
    {
        if (Camera.main)
        {
            Camera.main.transform.position = new Vector3(14f, 15f, -16f);
            Camera.main.transform.LookAt(Vector3.zero);
        }
        marker = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
        marker.name = "Navigation destination (area 1)";
        marker.transform.SetParent(transform, false);
        marker.transform.localScale = new Vector3(2 * StraightDriveTraining.DistanceTolerance, .04f, 2 * StraightDriveTraining.DistanceTolerance);
        marker.GetComponent<Collider>().enabled = false;
        var color = new MaterialPropertyBlock();
        color.SetColor("_BaseColor", Color.yellow);
        color.SetColor("_Color", Color.yellow);
        marker.GetComponent<Renderer>().SetPropertyBlock(color);
    }

    void OnGUI()
    {
        if (Application.isBatchMode || areas == null || areas[0]?.Score == null) return;
        var a = areas[0];
        var s = a.Score;
        GUILayout.BeginArea(new Rect(12, 12, 530, 175), GUI.skin.box);
        GUILayout.Label($"Ground navigation PPO · {(evaluate ? "Playback" : "Train")} · episode {a.Episode}/{target} · {Labels[a.Action]}");
        GUILayout.Label($"Distance {s.Distance:F2} m · initial goal bearing {a.TargetBearing:F1}°");
        GUILayout.Label($"Chassis turn {s.Offset:F1}° · {(s.PivotComplete ? "aligned" : "alignment pending")}");
        GUILayout.Label($"Drive reward {s.DriveReward:F3} · pivot reward {s.PivotReward:F3} · {s.Elapsed:F1}/{duration:F0} s");
        GUILayout.EndArea();
    }
}
