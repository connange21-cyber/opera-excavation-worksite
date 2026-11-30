using System;
using System.Collections.Generic;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

// -batchmode -nographics -executeMethod WorksiteFeeChecks.Run (without -quit).
public static class WorksiteFeeChecks
{
    const string Pending = "OperaSim.Worksite.FEE.Verify";
    const string GroundCuts = "OperaSim.Worksite.FEE.GroundCuts";
    const string HeadingCheck = "OperaSim.Worksite.FEE.HeadingCheck";

    static float[,] Heights(TerrainData data)
        => data.GetHeights(0, 0, data.heightmapResolution, data.heightmapResolution);

    static void RequireHeights(TerrainData data, float[,] expected)
    {
        var actual = Heights(data);
        if (actual.GetLength(0) != expected.GetLength(0) || actual.GetLength(1) != expected.GetLength(1) ||
            !actual.Cast<float>().SequenceEqual(expected.Cast<float>()))
            throw new Exception("Unexpected change to the worksite heightmap.");
    }

    public static void Run()
    {
        if (!Application.isBatchMode) throw new InvalidOperationException("Run the FEE check in a private batch editor.");
        EditorSceneManager.OpenScene(WorksitePpoWorkerBuild.ScenePath);
        SessionState.SetBool(Pending, true);
        EditorApplication.EnterPlaymode();
    }

    // Separate native regression for the actual seed-42 mound and the flat ground in front of the seed-1 excavator.
    public static void RunGroundCuts()
    {
        if (!Application.isBatchMode) throw new InvalidOperationException("Use a private batch editor.");
        EditorSceneManager.OpenScene(WorksitePpoWorkerBuild.ScenePath);
        SessionState.SetBool(GroundCuts, true);
        EditorApplication.EnterPlaymode();
    }

    // -executeMethod WorksiteFeeChecks.RunHeading -fee-pivot <steering-check.bin> -fee-brake <brake-check.bin>.
    // Generate the fixtures via Experiments.WorksiteFEE.check_steering (--write-heading-policy / --write-brake-policy).
    public static void RunHeading()
    {
        if (!Application.isBatchMode) throw new InvalidOperationException("Use a private batch editor.");
        string[] args = Environment.GetCommandLineArgs();
        int flag = Array.IndexOf(args, "-fee-pivot");
        if (flag < 0 || flag + 1 >= args.Length || !System.IO.File.Exists(args[flag + 1]))
            throw new ArgumentException("Supply the FEE direction-check checkpoint with -fee-pivot.");
        int brake = Array.IndexOf(args, "-fee-brake");
        if (brake >= 0 && (brake + 1 >= args.Length || !System.IO.File.Exists(args[brake + 1])))
            throw new ArgumentException("Supply the FEE brake checkpoint with -fee-brake.");
        EditorSceneManager.OpenScene(WorksitePpoWorkerBuild.ScenePath);
        SessionState.SetString(HeadingCheck, args[flag + 1]);
        SessionState.SetString(HeadingCheck + ".Brake", brake >= 0 ? args[brake + 1] : "");
        EditorApplication.EnterPlaymode();
    }

    static void VerifyHeadingRewardPath(ExcavationWorksite site)
    {
        site.SetFeeEnabled(true);
        var episode = new WorksiteStageEpisode(site, "pivot", 42, 60f, 1);
        var body = site.Rig.Chassis;
        Vector3 forward = Vector3.ProjectOnPlane(body.transform.forward, Vector3.up).normalized;
        void Aim(float degrees) =>
            site.SetTravelTarget(body.position + Quaternion.AngleAxis(degrees, Vector3.up) * (6f * forward));
        void CheckTick(float expected)
        {
            float actual = episode.Tick(.02f);
            if (Mathf.Abs(actual - expected) > .0001f)
                throw new Exception($"Expected heading reward {expected:F6}, got {actual:F6}");
        }
        Aim(40f);
        episode.Tick(.6f); // Capture the settled 40° reference.
        Aim(30f); CheckTick(.25f);
        Aim(40f); CheckTick(-.25f);
        Aim(50f); CheckTick(-.25f);
        Aim(40f); CheckTick(.25f);
        Aim(.25f); CheckTick((40f - .25f) / 40f);
        for (int i = 0; i < 50; i++) CheckTick(0);
        site.SetTravelTarget(body.position);
        CheckTick(0);
        if (episode.HeadingHoldSeconds != 0f) throw new Exception("Undefined bearing must reset the hold.");
        Aim(.25f); CheckTick(0);
        for (int i = 0; i < 50; i++) CheckTick(0);
        Aim(.75f); CheckTick(-.5f / 40f);
        if (episode.HeadingHoldSeconds != 0f) throw new Exception("Leaving the band must reset the hold.");
        Aim(.25f); CheckTick(.5f / 40f);
        for (int i = 0; i < 98; i++) CheckTick(0);
        if (episode.Done) throw new Exception("1.98 seconds in the band ended the episode.");
        Aim(.15f); CheckTick(1f + .1f / 40f);
        if (!episode.Success) throw new Exception("Two seconds in the band must succeed.");
        CheckTick(0);
        Debug.Log("FEE_HEADING_PATH_PASS start=40 near=+0.25 back=-0.25 outside=-0.25 return=+0.25 hold_reset=verified terminal=+1.0025");
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void VerifyHeading()
    {
        string policy = SessionState.GetString(HeadingCheck, "");
        if (policy.Length == 0) return;
        SessionState.EraseString(HeadingCheck);
        string brake = SessionState.GetString(HeadingCheck + ".Brake", "");
        SessionState.EraseString(HeadingCheck + ".Brake");
        var site = UnityEngine.Object.FindFirstObjectByType<ExcavationWorksite>();
        WorksitePpoWorker runner = null;
        string[] goals = brake.Length > 0 ? new[] { "-20", "20", "0", "0" } : new[] { "-20", "20" };
        float[] seconds = { 1.2f, 1.2f, 1.8f, 3.2f };
        int trial = 0;
        double deadline = EditorApplication.timeSinceStartup + 120;
        void Tick()
        {
            try
            {
                if (EditorApplication.timeSinceStartup > deadline) throw new TimeoutException("FEE heading preview.");
                if (!site || !site.Map || !site.Rig) return;
                if (runner != null && runner.Running) return;
                if (runner != null)
                {
                    bool shouldAlign = trial == 4;
                    string end = shouldAlign ? "heading_aligned" : "timeout";
                    string prefix = $"pivot / heading_align / {end} / reward ";
                    string suffix = $" / phase score {(shouldAlign ? 1f : 0f):P0}";
                    if (!runner.PreviewComplete || !runner.Status.StartsWith(prefix) || !runner.Status.EndsWith(suffix))
                        throw new Exception($"Unexpected result for goal {goals[trial - 1]}: {runner.Status}");
                    float reward = float.Parse(runner.Status.Substring(prefix.Length, runner.Status.Length - prefix.Length - suffix.Length));
                    if (trial <= 2 && !(reward > 0f && reward <= 1f))
                        throw new Exception($"Track turn should have earned partial progress by timeout: {runner.Status}");
                    if (shouldAlign && !(runner.PreviewHeadingHoldSeconds >= 1.9999f))
                        throw new Exception("Reported success before a continuous two-second hold.");
                    Debug.Log($"FEE_HEADING_PREVIEW goal={goals[trial - 1]} hold_s={runner.PreviewHeadingHoldSeconds:F3} {runner.Status}");
                    if (trial == goals.Length)
                    {
                        Debug.Log("FEE_HEADING_PASS");
                        EditorApplication.update -= Tick;
                        EditorApplication.Exit(0);
                        return;
                    }
                }
                else
                {
                    VerifyHeadingRewardPath(site);
                    runner = new GameObject("FEE heading preview check").AddComponent<WorksitePpoWorker>();
                }
                runner.BeginPreview(new WorksiteJob { stage = "pivot", phase = 1, policy = trial < 2 ? policy : brake, fee = true,
                    pivotGoal = goals[trial], seconds = seconds[trial],
                    timeScale = 5f, seed = 42 });
                trial++;
            }
            catch (Exception e)
            {
                Debug.LogException(e);
                EditorApplication.update -= Tick;
                EditorApplication.Exit(1);
            }
        }
        EditorApplication.update += Tick;
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void VerifyGroundCuts()
    {
        if (!SessionState.GetBool(GroundCuts, false)) return;
        SessionState.EraseBool(GroundCuts);
        var site = UnityEngine.Object.FindAnyObjectByType<ExcavationWorksite>();
        const int mound = 0, flat = 1, scrape = 2;
        int trial = -1, afterStop = -1;
        float start = 0, peak = 0, heldPeak = 0;
        bool released = false, stopped = false, passed = true;
        GameObject sled = null;
        float[,] before = null;
        double deadline = EditorApplication.timeSinceStartup + 90;
        void BeginCut()
        {
            site.SetFeeEnabled(true);
            site.BeginStage(trial == mound ? 42 : 1, "scoop", 2, manual: true,
                manualMaterial: new WorksiteFeeSoil.ManualMaterial { custom = true, cohesionKpa = 0, frictionDeg = 0 });
            // Supply the operator's commands below so the empty keyboard cannot overwrite them.
            var config = new SerializedObject(site);
            config.FindProperty("keyboardControl").boolValue = false;
            config.ApplyModifiedPropertiesWithoutUndo();
            before = Heights(site.Map.Surface.terrainData);
            if (trial == scrape)
            {
                sled = new GameObject("Loaded blade on flat ground outside both boxes");
                sled.transform.SetPositionAndRotation(site.transform.position + new Vector3(7f,.18f,5f), Quaternion.Euler(15,0,0));
                var shape = sled.AddComponent<BoxCollider>();
                shape.size = new Vector3(.7f,.13f,.08f);
                var rb = sled.AddComponent<Rigidbody>();
                rb.mass = 150f;
                rb.useGravity = false;
                rb.linearDamping = 20f;
                rb.sleepThreshold = 0;
                rb.constraints = RigidbodyConstraints.FreezePositionX | RigidbodyConstraints.FreezePositionZ | RigidbodyConstraints.FreezeRotation;
                var blade = sled.AddComponent<BucketRocks>();
                blade.BindSoil(site.Map.Soil);
                blade.cuttingFrame = sled.transform;
                blade.cuttingZone = new Bounds(Vector3.zero, shape.size + Vector3.one * .04f);
                sled.AddComponent<ConstantForce>().force = Vector3.down * 4000f;
            }
            start = Time.fixedTime;
            peak = 0;
        }
        void TickGround()
        {
            try
            {
                if (EditorApplication.timeSinceStartup > deadline) throw new TimeoutException("Ground cut check timeout.");
                if (!site || !site.Map || !site.Rig) return;
                if (trial < 0) { Time.timeScale = 5; trial = mound; BeginCut(); return; }
                var soil = site.Map.Soil;
                peak = Mathf.Max(peak, site.Fee.MeasuredForce.magnitude);
                float t = Time.fixedTime - start;
                if (trial == mound)
                    site.SetCommand(0, t < 5.5f ? 2 : t < 8 ? 4 : t < 10 ? 6 : t < 12 ? 3 : 5);
                if (trial == flat)
                    site.SetCommand(0, t < 3 ? 5 : t < 6 ? 2 : t < 9 ? 3 : t < 13 ? 6 : 4);
                if (trial == scrape && !released)
                {
                    heldPeak = Mathf.Max(heldPeak, site.Fee.MeasuredForce.magnitude);
                    if (t < 2) return;
                    passed &= heldPeak > 100f && soil.TrainingDugCount == 0;
                    Debug.Log($"FEE_FLAT_HOLD seed=1 grains={soil.TrainingDugCount} peak_edge_n={heldPeak:F0}");
                    sled.GetComponent<Rigidbody>().constraints = RigidbodyConstraints.FreezePositionX | RigidbodyConstraints.FreezeRotation;
                    sled.GetComponent<ConstantForce>().force = new Vector3(0,-4000f,8000f);
                    released = true;
                }
                if (trial == scrape && t >= 5f)
                {
                    if (!stopped)
                    {
                        sled.GetComponent<Rigidbody>().constraints |= RigidbodyConstraints.FreezePositionZ;
                        sled.GetComponent<ConstantForce>().force = Vector3.down * 4000f;
                        stopped = true;
                    }
                    if (t >= 5.25f && afterStop < 0) afterStop = soil.TrainingDugCount;
                }
                if (t < (trial == scrape ? 6.5f : 15f)) return;
                if (trial == scrape) passed &= soil.TrainingDugCount == afterStop;
                var data = site.Map.Surface.terrainData;
                var after = Heights(data);
                float maxDrop = 0f;
                for (int z = 0; z < after.GetLength(0); z++)
                for (int x = 0; x < after.GetLength(1); x++)
                    maxDrop = Mathf.Max(maxDrop, (before[z,x] - after[z,x]) * data.size.y);
                double inside = soil.TrainingInsideCutM3, outside = soil.TrainingOutsideCutM3;
                passed &= soil.TrainingDugCount > 0 && maxDrop > .001f && (trial == mound ? inside > 0 : outside > 0 && inside == 0);
                Debug.Log($"FEE_GROUND_CUT trial={trial} seed={site.ActiveLayoutSeed} grains={soil.TrainingDugCount} A_l={inside*1000:F2} outside_l={outside*1000:F2} max_drop_m={maxDrop:F4} peak_edge_n={peak:F0}");
                if (++trial <= scrape) { BeginCut(); return; }
                if (!passed) throw new Exception("Loaded dig, stationary hold or terrain deformation check failed.");
                Debug.Log("FEE_GROUND_CUTS_PASS");
                EditorApplication.update -= TickGround;
                EditorApplication.Exit(0);
            }
            catch (Exception e)
            {
                Debug.LogException(e);
                EditorApplication.update -= TickGround;
                EditorApplication.Exit(1);
            }
        }
        EditorApplication.update += TickGround;
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void Verify()
    {
        if (!SessionState.GetBool(Pending, false)) return;
        SessionState.EraseBool(Pending);
        var site = UnityEngine.Object.FindFirstObjectByType<ExcavationWorksite>();
        var obs = new float[WorksiteFeeSoil.Inputs];
        double timeout = EditorApplication.timeSinceStartup + 100;
        float start = 0, heading = 0, left = 0, peakReaction = 0, peakTorque = 0;
        int phase = 0;
        bool touched = false, teeth = false;
        int looseGrains = 0;
        float peakLimit = 0, peakOpposing = 0;
        bool yielded = false;
        bool manualVerified = false;
        float[,] originalManualHeights = null;
        Bounds originalCut = default, originalFill = default;
        Vector3 originalChassisPosition = default;
        Quaternion originalChassisRotation = default;
        GameObject testBlade = null;
        WorksitePpoWorker runner = null;
        string[] args = Environment.GetCommandLineArgs();
        string Checkpoint(string stage)
        {
            int i = Array.IndexOf(args, "-fee-" + stage);
            return i < 0 ? null : args[i + 1];
        }
        void Replay(string stage)
        {
            runner ??= new GameObject("FEE checkpoint replay check").AddComponent<WorksitePpoWorker>();
            string path = Checkpoint(stage);
            runner.BeginPreview(new WorksiteJob { stage = stage, policy = path, phase = stage == "pivot" ? 1 : 2, fee = true,
                evaluate = true, seconds = 3, timeScale = 5, seed = 42 });
            site.Observe(obs);
            int action = DigOnlyPpoPolicy.LoadWorksite(path, stage, true).BestAction(obs);
            Debug.Log($"FEE_IMPORTED stage={stage} inputs={obs.Length} first_argmax={action} policy={path}");
        }
        EditorApplication.update += Tick;
        void Begin()
        {
            site.BeginStage(42, "drive", 1);
            start = Time.fixedTime;
            heading = site.Rig.Heading;
        }
        void BeginCut(bool firm, bool fixture = false)
        {
            // Keep the machine and the mound identical; vary only the material episode.
            int material = 0;
            while (new WorksiteFeeSoil(site.Map, 42, material).ProfileName != (firm ? "firm" : "loose"))
                if (++material > 128) throw new Exception("Validation needs the supplied loose/firm catalog.");
            site.SetFeeEnabled(true, material);
            site.BeginStage(42, "scoop", 2, manual: fixture);
            var map = site.Map;
            var td = map.Surface.terrainData;
            if (fixture && !firm)
            {
                originalManualHeights = Heights(td);
                originalCut = map.DigZone;
                originalFill = map.FillZone;
                originalChassisPosition = site.Rig.Chassis.position;
                originalChassisRotation = site.Rig.Chassis.rotation;
            }
            if (fixture && firm)
                site.ApplyManualSoil(new WorksiteFeeSoil.ManualMaterial { profile = "firm" }, material);
            int n = td.heightmapResolution;
            var h = new float[n,n];
            Vector3 center = fixture ? site.transform.position + new Vector3(6f,0f,8f) :
                site.Rig.Chassis.position + site.Rig.Chassis.transform.forward * 3.8f;
            for (int z = 0; z < n; ++z)
            for (int x = 0; x < n; ++x)
            {
                Vector3 p = map.Surface.transform.position + new Vector3(x * td.heightmapScale.x, 0, z * td.heightmapScale.z);
                float d = new Vector2(p.x - center.x, p.z - center.z).magnitude;
                float height = fixture ? (Mathf.Abs(p.x-center.x) < 1.2f && p.z-center.z < 1.5f ?
                    .38f * Mathf.Clamp01((p.z - center.z) / .20f) : 0f) : .8f * Mathf.Max(0, 1 - d/1.35f);
                h[z,x] = .5f + height / td.size.y;
            }
            map.Soil.ResetTrainingEpisode(map.DigZone, map.FillZone, h);
            if (fixture)
            {
                if (testBlade) { testBlade.SetActive(false); UnityEngine.Object.Destroy(testBlade); }
                testBlade = new GameObject("FEE constant-load blade sled");
                testBlade.transform.position = center + new Vector3(0,.14f,-.22f);
                var shape = testBlade.AddComponent<BoxCollider>();
                shape.size = new Vector3(.70f,.18f,.07f);
                var rb = testBlade.AddComponent<Rigidbody>();
                rb.mass = 150f;
                rb.useGravity = false;
                rb.sleepThreshold = 0;
                rb.linearDamping = 20f;
                rb.constraints = RigidbodyConstraints.FreezePositionX | RigidbodyConstraints.FreezePositionY | RigidbodyConstraints.FreezeRotation;
                var bucket = testBlade.AddComponent<BucketRocks>();
                bucket.BindSoil(map.Soil);
                bucket.cuttingFrame = testBlade.transform;
                bucket.cuttingZone = new Bounds(Vector3.zero, shape.size + Vector3.one * .12f);
                testBlade.AddComponent<ConstantForce>().force = Vector3.forward * 8000f;
            }
            start = Time.fixedTime;
            peakLimit = peakOpposing = 0;
            yielded = false;
        }
        void CheckManualSoil()
        {
            var map = site.Map;
            var chassis = site.Rig.Chassis;
            var td = map.Surface.terrainData;
            var heights = Heights(td);
            var chassisPosition = chassis.position;
            var chassisRotation = chassis.rotation;
            var tip = map.Tip.position;
            var cut = map.DigZone;
            var fill = map.FillZone;
            int seed = site.ActiveLayoutSeed;
            int dug = map.Soil.TrainingDugCount;
            var volume = map.Soil.TrainingInsideCutM3 + map.Soil.TrainingOutsideCutM3;
            HashSet<RockObjectDetector> ActiveGrains() => UnityEngine.Object.FindObjectsByType<RockObjectDetector>()
                .Where(rock => rock.manager == map.Soil).ToHashSet();
            var active = ActiveGrains();
            float looseLimit = site.Fee.HorizontalLimitN(.2f);
            var firm = new WorksiteFeeSoil.ManualMaterial { profile = "firm" };
            var custom = new WorksiteFeeSoil.ManualMaterial { custom = true, cohesionKpa = 88f, frictionDeg = 36f };
            if (!site.CanEditManualSoil || dug == 0 || active.Count == 0 || volume <= 0 ||
                !WorksiteFeeSoil.ManualProfileNames().Contains("firm"))
                throw new Exception("Manual material test needs a previously excavated FEE worksite and a firm preset.");
            site.ApplyManualSoil(firm, 0);
            float firmLimit = site.Fee.HorizontalLimitN(.2f);
            if (site.Fee.ProfileName != "firm" || firmLimit <= looseLimit)
                throw new Exception("Firm preset failed to increase the FEE threshold.");
            try
            {
                site.RestartManualSoil(new WorksiteFeeSoil.ManualMaterial { custom = true, frictionDeg = 90f }, 0);
                throw new Exception("Accepted an invalid manual friction angle.");
            }
            catch (ArgumentException) { }
            if (site.Fee.ProfileName != "firm" || site.Rig.Chassis != chassis)
                throw new Exception("Invalid material input reset the manual run.");
            site.ApplyManualSoil(custom, 0);
            if (site.Fee.ProfileName != "custom" || site.Fee.CohesionPa != 88000f || site.Fee.FrictionDeg != 36f)
                throw new Exception("The manual kPa or degree input did not reach the active FEE model.");
            RequireHeights(td, heights);
            if (site.ActiveLayoutSeed != seed || map.DigZone != cut || map.FillZone != fill ||
                chassis.position != chassisPosition || chassis.rotation != chassisRotation || map.Tip.position != tip ||
                dug != map.Soil.TrainingDugCount || volume != map.Soil.TrainingInsideCutM3 + map.Soil.TrainingOutsideCutM3 ||
                !active.SetEquals(ActiveGrains()))
                throw new Exception("Changing only the material disturbed the live worksite.");

            site.RestartManualSoil(custom, 0);
            RequireHeights(map.Surface.terrainData, originalManualHeights);
            if (site.ActiveLayoutSeed != seed || map.DigZone != originalCut || map.FillZone != originalFill ||
                site.Rig.Chassis.position != originalChassisPosition ||
                Quaternion.Angle(site.Rig.Chassis.rotation, originalChassisRotation) > .05f ||
                map.Soil.TrainingDugCount != 0 || site.Fee.CohesionPa != 88000f || site.Fee.FrictionDeg != 36f)
                throw new Exception("Same-seed restart failed to restore the layout, machine pose or custom material.");
            Debug.Log($"FEE_MANUAL_SOIL_PASS seed={seed} live_emitted_grains={dug} live_active_grains={active.Count} loose_20cm_n={looseLimit:F2} firm_20cm_n={firmLimit:F2} restarted_c_pa={site.Fee.CohesionPa:F0} restarted_phi_deg={site.Fee.FrictionDeg:F1}");
        }
        void Tick()
        {
            try
            {
                if (EditorApplication.timeSinceStartup > timeout) throw new TimeoutException($"FEE check phase {phase}.");
                if (!site || !site.Map || !site.Rig) return;
                if (phase == 0)
                {
                    site.SetFeeEnabled(true);
                    Begin();
                    // Known cross-engine vector for the shipped material catalog. A customized catalog still
                    // exercises the same physical reaction test below.
                    var f = site.Fee;
                    float limit = f.HorizontalLimitN(.2f);
                    if (!(limit > 0) || f.HorizontalLimitN(0) != 0) throw new Exception("Invalid FEE threshold.");
                    Debug.Log($"FEE_SAMPLE seed=42 profile={f.ProfileName} c_pa={f.CohesionPa:F3} phi_deg={f.FrictionDeg:F5} horizontal_20cm_n={limit:F3}");
                    site.SetCommand(0, 2);
                    Time.timeScale = 5;
                    phase++;
                    return;
                }
                site.Observe(obs);
                foreach (float v in obs) if (!float.IsFinite(v)) throw new Exception("Non-finite FEE observation.");
                if (phase == 6 || phase == 7)
                {
                    if (runner.Running) return;
                    if (!runner.PreviewComplete) throw new Exception("FEE policy preview failed: " + runner.Status);
                    Debug.Log("FEE_PLAYBACK " + runner.Status);
                    if (phase == 6 && Checkpoint("scoop") != null) { Replay("scoop"); phase = 7; }
                    else { BeginCut(false); phase = 4; }
                    return;
                }
                float elapsed = Time.fixedTime - start;
                if (phase == 1)
                {
                    peakReaction = Mathf.Max(peakReaction, site.Fee.MeasuredForce.magnitude);
                    peakTorque = Mathf.Max(peakTorque, Mathf.Abs(site.Map.Joints[0].driveForce[0]));
                    touched |= site.Rig.BucketGrounded;
                    teeth |= site.Rig.BucketTeethGrounded;
                    // Sweep the bucket through several contact faces with the boom loaded.
                    if (elapsed > 3) site.SetCommand(0, elapsed < 7 ? 5 : 6);
                    if (elapsed < 11f) return;
                    if (peakReaction < 20 || peakTorque < 20 || site.Map.Soil.TrainingDugCount != 0)
                        throw new Exception($"Navigation contact test failed. reaction={peakReaction}, torque={peakTorque}, grains={site.Map.Soil.TrainingDugCount} floor={touched} teeth={teeth} tip={site.Map.Tip.position}");
                    Begin();
                    site.SetCommand(3, 0);
                    phase++;
                    return;
                }
                if (phase < 4 && elapsed < 4f) return;
                float yaw = Mathf.DeltaAngle(heading, site.Rig.Heading);
                if (phase == 2)
                {
                    left = yaw;
                    Begin();
                    site.SetCommand(4, 0);
                    phase++;
                    return;
                }
                if (phase == 3)
                {
                    Debug.Log($"FEE_PROBE peak_native_tooth_reaction_n={peakReaction:F1} peak_boom_drive_nm={peakTorque:F1} left_yaw_deg={left:F2} right_yaw_deg={yaw:F2}");
                    if (left >= -1f || yaw <= 1f) throw new Exception("Direct chassis turns failed the signed yaw comparison.");
                    if (Checkpoint("pivot") != null) { Replay("pivot"); phase = 6; }
                    else if (Checkpoint("scoop") != null) { Replay("scoop"); phase = 7; }
                    else { BeginCut(false); phase = 4; }
                    return;
                }
                var soil = site.Fee;
                peakLimit = Mathf.Max(peakLimit, soil.RequiredN);
                peakOpposing = Mathf.Max(peakOpposing, soil.AvailableN);
                yielded |= soil.Yielded;
                if (phase == 4) site.SetCommand(0, elapsed < 5.5f ? 2 : elapsed < 8 ? 4 : elapsed < 10 ? 6 : elapsed < 12 ? 3 : 5);
                if (phase == 8 && !manualVerified && site.Map.Soil.TrainingDugCount > 0)
                {
                    CheckManualSoil();
                    manualVerified = true;
                    BeginCut(false, fixture: true);
                    return;
                }
                if (elapsed < (phase == 4 ? 15f : 5f)) return;
                int grains = site.Map.Soil.TrainingDugCount;
                double removed = site.Map.Soil.TrainingInsideCutM3 + site.Map.Soil.TrainingOutsideCutM3;
                if (Math.Abs(removed - grains * site.Map.Soil.TrainingParticleVolume) > .0001 * Math.Max(1, grains))
                    throw new Exception("Removed terrain volume and emitted grain volume disagree.");
                Debug.Log($"FEE_CUT phase={phase} profile={soil.ProfileName} c_pa={soil.CohesionPa:F2} phi_deg={soil.FrictionDeg:F3} max_required_n={peakLimit:F2} max_opposing_n={peakOpposing:F2} yielded={yielded} grains={grains} terrain_removed_l={removed*1000:F2}");
                if (phase == 4)
                {
                    if (grains == 0) throw new Exception("Excavator did not detach physical grains from the mound.");
                    BeginCut(false, fixture: true);
                    phase = 8;
                    return;
                }
                if (phase == 8)
                {
                    looseGrains = grains;
                    if (!manualVerified) throw new Exception("Manual material change was not exercised on a live grain.");
                    BeginCut(true, fixture: true);
                    phase++;
                    return;
                }
                if (looseGrains == 0 || grains != 0) throw new Exception("Constant-load blade did not separate the two materials.");
                site.SetFeeEnabled(false);
                Begin();
                site.Observe(new float[ExcavationWorksite.ObservationCount]);
                Debug.Log("FEE_UNITY_PASS");
                EditorApplication.update -= Tick;
                EditorApplication.Exit(0);
            }
            catch (Exception e)
            {
                Debug.LogException(e);
                EditorApplication.update -= Tick;
                EditorApplication.Exit(1);
            }
        }
    }
}
