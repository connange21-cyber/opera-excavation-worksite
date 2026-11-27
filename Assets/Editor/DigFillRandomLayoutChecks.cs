using System;
using System.Linq;
using System.Reflection;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

public static class DigFillRandomLayoutChecks
{
    static readonly float[] StartingAngles = { -46f, 114f, 46f, 0f };
    const string FixedScene = "Assets/Scenes/DigAndFillTraining.unity";
    const string RandomScene = "Assets/Scenes/DigAndFillRandomized.unity";
    const string Pending = "OperaSim.DigFill.RandomLayoutCheck";
    const string ManualPending = Pending + ".Manual";

    public static void Run()
    {
        if (!Application.isBatchMode) throw new InvalidOperationException("Run this check in batch mode.");
        EditorSceneManager.OpenScene(FixedScene);
        SessionState.SetBool(Pending, true);
        EditorApplication.isPlaying = true;
    }

    public static void RunManual()
    {
        if (!Application.isBatchMode) throw new InvalidOperationException("Run this check in batch mode.");
        EditorSceneManager.OpenScene(RandomScene);
        SessionState.SetBool(ManualPending, true);
        EditorApplication.isPlaying = true;
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void WatchManual()
    {
        if (!SessionState.GetBool(ManualPending, false)) return;
        SessionState.EraseBool(ManualPending);
        var map = FindMap(SceneManager.GetSceneByPath(RandomScene));
        var agent = map.GetComponent<DigFillTrainingAgent>();
        DigFillTrainingMap other = null;
        DigFillTrainingAgent otherAgent = null;
        Bounds firstA = default, firstB = default;
        bool restarting = false, checkedFreshReset = false;
        bool leftReachedRear = false, rightReachedRear = false;
        double deadline = EditorApplication.timeSinceStartup + 50;
        EditorApplication.update += Tick;

        void Tick()
        {
            try
            {
                Require(EditorApplication.timeSinceStartup < deadline, "Manual layout check timed out.");
                Require(agent.Error == null, agent.Error);
                if (!other)
                {
                    if (agent.Elapsed <= 0) return;
                    Require(agent.GetComponent<DigFillManualControls>() && agent.SaveDirectory == null, "Bare Play did not start manual control.");
                    firstA = map.DigZone;
                    firstB = map.FillZone;
                    CheckChassis(map);
                    for (int i = 0; i < StartingAngles.Length; i++)
                        Near(map.Joints[i].xDrive.target, StartingAngles[i], .001, $"Starting joint {i}");
                    other = map.CreateSibling(map.transform.position + new Vector3(48, 0, 48));
                    otherAgent = other.GetComponent<DigFillTrainingAgent>();
                    otherAgent.seed = agent.seed;
                    return;
                }
                Require(otherAgent.Error == null, otherAgent.Error);
                if (!restarting && otherAgent.Elapsed <= 0) return;
                if (restarting && map.DigZone.Equals(firstA) && map.FillZone.Equals(firstB)) return;
                Vector3 offset = other.transform.position - map.transform.position;
                Require(Vector3.Distance(map.DigZone.center, other.DigZone.center - offset) < .001f &&
                        Vector3.Distance(map.FillZone.center, other.FillZone.center - offset) < .001f,
                        "Independent manual trials did not reproduce the seeded layout sequence.");
                if (!restarting)
                {
                    float left = SwingAngle(map), right = SwingAngle(other);
                    leftReachedRear |= left <= -155f;
                    rightReachedRear |= right >= 155f;
                    agent.SetManualAction(leftReachedRear ? 0 : 7);
                    otherAgent.SetManualAction(rightReachedRear ? 0 : 8);
                    Require(!agent.ManualTrialFinished && !otherAgent.ManualTrialFinished,
                        $"Could not swing to the rear in both directions. Actual angles {left:F1}, {right:F1}; targets {map.Joints[3].xDrive.target:F1}, {other.Joints[3].xDrive.target:F1}.");
                    if (!leftReachedRear || !rightReachedRear) return;
                    Debug.Log($"DIG_FILL_SWING_REAR left_deg={left:F1} right_deg={right:F1}");
                    CheckChassis(map);
                    CheckChassis(other);
                    double before = map.Soil.TerrainFillVolume;
                    Change(map, map.FillZone.center, .005f);
                    Near(map.Soil.TerrainFillVolume - before, .005f, .00006, "Manual B edit");
                    restarting = true;
                    agent.RestartManualTrial();
                    otherAgent.RestartManualTrial();
                    return;
                }
                CheckChassis(map);
                for (int i = 0; i < StartingAngles.Length; i++)
                    Near(map.Joints[i].xDrive.target, StartingAngles[i], .001, $"Joint {i} after restart");
                if (!checkedFreshReset)
                {
                    Near(map.Soil.TerrainCutVolume, 0, .000001, "Manual restart kept the cut score");
                    Near(map.Soil.TerrainFillVolume, 0, .000001, "Manual restart kept the fill score");
                    Near(Surface(map, map.DigZone.center), .62, .02, "Manual restart mound");
                    Near(Surface(map, map.FillZone.center), -.32, .02, "Manual restart pit");
                    checkedFreshReset = true;
                }
                if (agent.Elapsed <= 0) return; // Check the chassis again after the second warm-up.
                Debug.Log("DIG_FILL_RANDOM_MANUAL_CHECK_PASS");
                EditorApplication.update -= Tick;
                EditorApplication.Exit(0);
            }
            catch (Exception error)
            {
                EditorApplication.update -= Tick;
                Debug.LogException(error);
                EditorApplication.Exit(1);
            }
        }
    }

    static float SwingAngle(DigFillTrainingMap map) =>
        Mathf.DeltaAngle(0f, map.Joints[3].jointPosition[0] * Mathf.Rad2Deg);

    static void CheckChassis(DigFillTrainingMap map)
    {
        var chassis = map.Machine.GetComponent<Rigidbody>();
        var root = map.Machine.Find("base_link").GetComponent<ArticulationBody>();
        Require(chassis.isKinematic && root.isRoot && root.immovable,
            $"Expected a fixed chassis and articulation root. Rigidbody kinematic={chassis.isKinematic}, root={root.isRoot}, immovable={root.immovable}, chassis={chassis.position:F4}, base_link={root.transform.position:F4}.");
        Vector3 spawn = map.transform.position + Vector3.up * .08f;
        foreach (Transform body in new[] { chassis.transform, root.transform })
        {
            Near(Vector3.Distance(body.position, spawn), 0, .001, body.name + " displacement from spawn");
            Near(Quaternion.Angle(body.rotation, Quaternion.identity), 0, .01, body.name + " rotation from spawn");
        }
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void Check()
    {
        if (!SessionState.GetBool(Pending, false)) return;
        SessionState.EraseBool(Pending);
        try
        {
            var fixedMap = FindMap(SceneManager.GetSceneByPath(FixedScene));
            fixedMap.GetComponent<DigFillTrainingAgent>().enabled = false;
            Require(!fixedMap.RandomizeBoxLayout, "Fixed scene randomization is enabled.");
            Bounds fixedA = fixedMap.DigZone, fixedB = fixedMap.FillZone;
            fixedMap.ResetTrialLayout(1629);
            Require(fixedA.Equals(fixedMap.DigZone) && fixedB.Equals(fixedMap.FillZone), "Fixed boxes moved after reset.");
            CheckMarker(fixedMap, "A - excavation", fixedA);
            CheckMarker(fixedMap, "B - deposited soil", fixedB);
            Near(Surface(fixedMap, fixedMap.transform.position + new Vector3(.16f, 0, 3.65f)), .62, .02, "Fixed mound");
            Near(Surface(fixedMap, fixedMap.transform.position + new Vector3(3.24f, 0, 1.69f)), -.32, .02, "Fixed pit");

            SceneManager.sceneLoaded += CheckRandomScene;
            EditorSceneManager.LoadSceneInPlayMode(RandomScene, new LoadSceneParameters(LoadSceneMode.Single));
        }
        catch (Exception error)
        {
            Debug.LogException(error);
            EditorApplication.Exit(1);
        }
    }

    static void CheckRandomScene(Scene scene, LoadSceneMode mode)
    {
        if (scene.path != RandomScene) return;
        SceneManager.sceneLoaded -= CheckRandomScene;
        try
        {
            var map = FindMap(scene);
            map.GetComponent<DigFillTrainingAgent>().enabled = false;
            Require(map.RandomizeBoxLayout, "Randomized scene uses fixed layout.");
            Vector2 bearings = new SerializedObject(map).FindProperty("bearingRange").vector2Value;
            Near(bearings.y - bearings.x, 360, .001, "Angular coverage of the randomized scene");
            var worker = map.CreateSibling(map.transform.position + new Vector3(48, 0, 48));
            worker.GetComponent<DigFillTrainingAgent>().enabled = false;
            int seed = 42;
            map.ResetTrialLayout(seed);
            Bounds firstA = map.DigZone, firstB = map.FillZone;
            // The default random windows overlap between episodes. Swap the two tracker
            // footprints once so a tracker left at the previous site would necessarily fail.
            map.Soil.ResetTrainingEpisode(firstB, firstA);
            Change(map, firstA.center, .005f);
            Near(map.Soil.TerrainFillVolume, .005, .00006, "Rebuilding the B footprint at the old A");
            Near(map.Soil.TerrainCutVolume, 0, .000001, "Old A is still scoring as cut");
            worker.ResetTrialLayout(seed);
            Require(Vector3.Distance(worker.DigZone.center - worker.transform.position, firstA.center - map.transform.position) < .001f
                 && Vector3.Distance(worker.FillZone.center - worker.transform.position, firstB.center - map.transform.position) < .001f,
                    "Worker offset changed a seeded layout.");
            int[] cutOctants = new int[8], fillOctants = new int[8];
            for (int i = 0; i < 64; i++)
            {
                map.ResetTrialLayout(seed + i * 7919);
                if (i == 0 || i == 63)
                {
                    map.LockChassisAndSwing = true;
                    map.ResetMachine();
                    CheckChassis(map);
                    for (int joint = 0; joint < map.Joints.Length; joint++)
                        Near(map.Joints[joint].jointPosition[0] * Mathf.Rad2Deg, StartingAngles[joint], .01, $"Actual starting angle {joint}");
                }
                Require(!map.DigZone.Intersects(map.FillZone), "Overlapping zones.");
                Vector3 a = map.DigZone.center - map.transform.position, b = map.FillZone.center - map.transform.position;
                cutOctants[LayoutOctant(a)]++;
                fillOctants[LayoutOctant(b)]++;
                Near(Surface(map, map.DigZone.center), .62, .02, "Mound did not follow cut box");
                Near(Surface(map, map.FillZone.center), -.32, .02, "Pit did not follow fill box");
                CheckMarker(map, "A - excavation", map.DigZone);
                CheckMarker(map, "B - deposited soil", map.FillZone);
                Near(map.Soil.TerrainCutVolume, 0, .000001, "Cut did not reset");
                Near(map.Soil.TerrainFillVolume, 0, .000001, "Fill did not reset");
                const float volume = .005f;
                Change(map, map.DigZone.center, -volume);
                Change(map, map.FillZone.center, volume);
                Near(map.Soil.TerrainCutVolume, volume, .00006, "Cut against episode ground");
                Near(map.Soil.TerrainFillVolume, volume, .00006, "Fill against episode ground");
                Near(worker.Soil.TerrainCutVolume + worker.Soil.TerrainFillVolume, 0, .000001, "Worker soil leaked");
            }
            Require(cutOctants.All(count => count > 0) && fillOctants.All(count => count > 0),
                $"Both roles must reach all eight directions: A=[{string.Join(",", cutOctants)}], B=[{string.Join(",", fillOctants)}].");
            Require(Vector3.Distance(map.DigZone.center, firstA.center) > .001f &&
                    Vector3.Distance(map.FillZone.center, firstB.center) > .001f, "Different seeds returned a constant layout.");
            map.ResetTrialLayout(seed);
            Require(firstA.Equals(map.DigZone) && firstB.Equals(map.FillZone), "Layout did not repeat for the same seed.");
            Debug.Log($"DIG_FILL_RANDOM_LAYOUT_CHECK_PASS cut_octants=[{string.Join(",", cutOctants)}] fill_octants=[{string.Join(",", fillOctants)}]");
            EditorApplication.Exit(0);
        }
        catch (Exception error)
        {
            Debug.LogException(error);
            EditorApplication.Exit(1);
        }
    }

    // Bins are centered on front, front-right, right, rear-right, rear, rear-left, left, front-left.
    static int LayoutOctant(Vector3 localCenter)
    {
        float radius = new Vector2(localCenter.x, localCenter.z).magnitude;
        Require(radius >= 3.1f - .0001f && radius <= 4.2f + .0001f, $"Box center outside the work radius: {radius:F3} m.");
        float degrees = Mathf.Atan2(localCenter.x, localCenter.z) * Mathf.Rad2Deg;
        return Mathf.FloorToInt(Mathf.Repeat(degrees + 22.5f, 360f) / 45f);
    }

    static DigFillTrainingMap FindMap(Scene scene) =>
        scene.GetRootGameObjects().Select(root => root.GetComponent<DigFillTrainingMap>()).Single(map => map);

    static float Surface(DigFillTrainingMap map, Vector3 point)
    {
        var terrain = map.Soil.GetComponent<Terrain>();
        var local = point - terrain.transform.position;
        var data = terrain.terrainData;
        return terrain.transform.position.y - map.transform.position.y
             + data.GetInterpolatedHeight(local.x / data.size.x, local.z / data.size.z);
    }

    static void CheckMarker(DigFillTrainingMap map, string name, Bounds zone)
    {
        var line = map.transform.Find(name).GetComponent<LineRenderer>();
        Require(line.positionCount == 4 && line.loop, name + " marker missing.");
        for (int i = 0; i < 4; i++)
        {
            Vector3 p = line.GetPosition(i);
            if (!line.useWorldSpace) p = line.transform.TransformPoint(p);
            Near(Mathf.Abs(p.x - zone.center.x), zone.extents.x, .001, name + " marker X");
            Near(Mathf.Abs(p.z - zone.center.z), zone.extents.z, .001, name + " marker Z");
        }
    }

    static void Change(DigFillTrainingMap map, Vector3 point, float volume)
    {
        var change = typeof(SoilParticleSettings).GetMethod("TryChangeTrainingHeight", BindingFlags.NonPublic | BindingFlags.Instance);
        Require((bool)change.Invoke(map.Soil, new object[] { point, volume, false }), "Test terrain edit failed.");
    }

    static void Near(double actual, double expected, double eps, string label) =>
        Require(Math.Abs(actual - expected) <= eps, $"{label}: expected {expected:F5}, got {actual:F5}.");

    static void Require(bool ok, string message)
    {
        if (!ok) throw new InvalidOperationException(message);
    }
}
