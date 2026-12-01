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

    public static void RunPreviewStatistics()
    {
        var stats = new WorksitePreviewStatistics(hasBladeSensor: true, hasReward: true);
        stats.StartRound(5, 8);
        stats.Sample(2, null, 0, 5, 8);
        if (stats.CurrentMeanBladeN.HasValue || stats.MeanFillL.HasValue)
            throw new Exception("An airborne bucket or an unfinished session was reported as a measurement.");
        stats.Sample(.5f, 120, 1, 15, 20);
        stats.Sample(.5f, 0, -2, 45, 17); // Contact with zero load still contributes contact time.
        stats.Sample(2, null, -2, 45, 18);
        if (stats.CurrentMeanBladeN != 60 || stats.CurrentCutL != 40 || stats.CurrentFillL != 10 || stats.MeanReward.HasValue)
            throw new Exception("Contact gating, post-settling baseline or incomplete preview statistics are incorrect.");
        stats.FinishRound();
        stats.StartRound(0, 4);
        stats.Sample(3, null, 4, 10, -2);
        if (stats.CompletedRounds != 1 || stats.CurrentMeanBladeN.HasValue || stats.CurrentFillL != -6 ||
            stats.MeanBladeN != 60 || stats.MeanReward != -2 || stats.MeanCutL != 40 || stats.MeanFillL != 10)
            throw new Exception("The unfinished second round changed the completed-round averages.");
        stats.FinishRound();
        if (stats.CompletedRounds != 2 || stats.MeanBladeN != 60 || stats.MeanReward != 1 || stats.MeanCutL != 25 || stats.MeanFillL != 2)
            throw new Exception("A contactless episode belongs in the reward and volume averages only.");
        stats.StartRound(0, 0);
        stats.Sample(3, 20, 0, 0, 0);
        stats.FinishRound();
        if (stats.MeanBladeN != 30) throw new Exception("Blade load must be weighted by contact duration over all rounds.");
        Debug.Log("WORKSITE PREVIEW STATISTICS PASS");
    }

    // -batchmode -quit -executeMethod WorksiteFeeChecks.RunScoopRetention
    public static void RunScoopRetention()
    {
        var window = new WorksiteStageEpisode.ScoopRetentionWindow();
        void Step(int ticks, float litres, float y, bool clear, float gain, bool success)
        {
            for (int i = 1; i <= ticks; i++)
            {
                float actual = window.Advance(.02f, litres / 1000f, y, clear, out bool done);
                float expected = i == ticks ? gain : 0f;
                if (Mathf.Abs(actual - expected) > .00001f || done != (i == ticks && success))
                    throw new Exception($"4A-5 retention tick {i}/{ticks}, {litres} L: reward {actual}, expected {expected}, success {done}.");
            }
        }

        Step(1, 60, 0, false, 0, false);
        Step(95, 60, .15f, true, 0, false);
        Step(5, 30, .15f, true, .4f, false); // 60 L briefly, but only 30 L stayed for 2 s.
        Step(99, 60, .15f, true, 0, false);
        Step(1, 60, .15f, true, .4f, true); // now 60 L continuously, total retention credit 0.8.
        Step(1, 0, .15f, true, 0, false);
        Step(100, 60, .15f, true, 0, false); // emptying the bucket resets the lifting reference.
        Step(99, 60, .30f, true, 0, false);
        Step(1, 60, .30f, false, 0, false);
        Step(100, 60, .30f, true, 0, true); // new uninterrupted hold; same volume awards zero.
        window = new WorksiteStageEpisode.ScoopRetentionWindow();
        Step(1, 80, 0, false, 0, false);
        Step(100, 80, .15f, true, 1f, true); // A fresh episode can earn at most one retention point.
        Debug.Log("WORKSITE SCOOP RETENTION PASS");
    }

    static void VerifyDumpReward(ExcavationWorksite site, string dumpCheckpoint)
    {
        if (!WorksiteJob.PhaseNames("dump", true).SequenceEqual(new[] { "deposit" }) ||
            !WorksiteJob.PhaseNames("dump").SequenceEqual(new[] { "deposit", "deliver" }))
            throw new Exception("Unexpected FEE or legacy dump curriculum.");
        site.SetFeeEnabled(true);
        try
        {
            new WorksiteStageEpisode(site, "dump", 42, 60f, 2);
            throw new Exception("FEE accepted the retired 4B-2 phase.");
        }
        catch (ArgumentOutOfRangeException) { }

        // Supply measured volumes at the real handoff and at each physics tick. This makes
        // a re-excavation and a delivery exactly at 70% independent of a learned policy.
        var beginDump = typeof(WorksiteStageEpisode).GetMethod("BeginDump",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
        var retained = typeof(SoilParticleSettings).GetProperty(nameof(SoilParticleSettings.TrainingRetainedCutSourceM3));
        void Check(bool fee, int phase, float bonus)
        {
            site.SetFeeEnabled(fee);
            var episode = new WorksiteStageEpisode(site, "dump", 42, 60f, phase);
            episode.Tick(.6f);
            if (!episode.NeedsScoop || episode.Tick(.02f) != 0f) throw new Exception("Dump setup credited a training reward.");
            beginDump.Invoke(episode, new object[] { .075f, .020f }); // 75 L of A in the bucket, 20 L already in B.
            if (fee && phase == 0 && dumpCheckpoint != null)
            {
                var inputs = new float[WorksiteFeeSoil.Inputs];
                episode.Observe(inputs);
                var policy = DigOnlyPpoPolicy.LoadWorksite(dumpCheckpoint, "dump", fee: true);
                Debug.Log($"FEE_IMPORTED stage=dump phase={episode.PhaseName} inputs={inputs.Length} first_argmax={policy.BestAction(inputs)}");
            }
            void Sample(double litresInB, float expectedReward, bool done = false)
            {
                retained.SetValue(site.Map.Soil, litresInB / 1000d);
                float actual = episode.Tick(.02f);
                if (Mathf.Abs(actual - expectedReward) > .00001f || episode.Success != done || episode.Done != done)
                    throw new Exception($"Dump (fee={fee}, phase={phase}, {litresInB} L) reward={actual}, expected={expectedReward}, end={episode.End}.");
            }
            Sample(20, 0);
            Sample(50, .4f);
            if (Mathf.Abs(episode.PhaseScore - (phase == 2 ? 0f : .4f / .7f)) > .00001f)
                throw new Exception("Dump progress score does not match the selected phase.");
            Sample(35, -.2f);
            Sample(72.425, .499f);
            Sample(72.5, .001f + bonus, true);
            Sample(72.5, 0f, true);
            if (episode.End != "source_retained_in_B" || episode.PhaseScore != 1f)
                throw new Exception("Dump completed with the wrong score or reason.");
        }
        Check(true, 0, 1f); // Default/full-skill preview resolves to the merged phase.
        Check(true, 1, 1f);
        Check(false, 1, 0f);
        Check(false, 2, 1f);
        VerifyDumpApproach(site, fee: true);
        VerifyDumpApproach(site, fee: false);
        Debug.Log("WORKSITE FEE DUMP PASS loaded approach, signed delivery, exact 70% threshold, single +1 bonus, legacy phases");
    }

    static void VerifyDumpApproach(ExcavationWorksite site, bool fee)
    {
        const System.Reflection.BindingFlags fields = System.Reflection.BindingFlags.Instance |
            System.Reflection.BindingFlags.NonPublic;
        var type = typeof(WorksiteStageEpisode);
        var begin = type.GetMethod("BeginDump", fields);
        var reward = type.GetMethod("DumpReward", fields);
        site.SetFeeEnabled(fee);
        var episode = new WorksiteStageEpisode(site, "dump", 42, 60f, 1);
        episode.Tick(.6f);
        var metrics = (WorksiteRolloutMetrics)type.GetField("metrics", fields).GetValue(episode);
        Bounds box = site.Map.FillZone;
        var tip = site.Map.Tip;
        var original = tip.position;
        // Move the measured blade marker horizontally above the real B bounds.
        void Position(float outside) => tip.position = new Vector3(box.max.x + outside, box.max.y + 5f, box.center.z);
        void Begin(float outside)
        {
            Position(outside);
            begin.Invoke(episode, new object[] { .075f, 0f });
        }
        void Sample(float outside, float carriedM3, float expectedFeeReward)
        {
            Position(outside);
            metrics.payload_a_m3 = carriedM3;
            float actual = (float)reward.Invoke(episode, null);
            if (Mathf.Abs(actual - (fee ? expectedFeeReward : 0f)) > .00001f || episode.Success || episode.PhaseScore != 0f)
                throw new Exception($"Unexpected dump approach reward {actual} at distance {outside} with load {carriedM3}.");
        }
        try
        {
            Begin(4f);
            Sample(4f, .075f, 0f);
            Sample(3f, .075f, .075f);
            Sample(2f, .0375f, .0375f);
            Sample(3f, .075f, 0f);
            Sample(2f, .075f, 0f);
            Sample(1f, 0f, 0f);
            Sample(2f, .075f, 0f);
            Sample(1f, .075f, 0f);
            Sample(-.25f, .090f, .075f);
            Sample(-.25f, .050f, 0f);
            if (Mathf.Abs(metrics.dump_approach_reward - (fee ? .1875f : 0f)) > .00001f ||
                Mathf.Abs(metrics.peak_dump_entry_load_m3 - (fee ? .090f : 0f)) > .00001f)
                throw new Exception("Unexpected total approach reward or peak load above B.");
            Begin(-.25f); // Handoff already above B.
            Sample(2f, .075f, 0f);
            Sample(-.25f, .02f, 0f);
            if (metrics.dump_approach_reward != 0f || metrics.peak_dump_entry_load_m3 != (fee ? .075f : 0f))
                throw new Exception("Unexpected approach credit or entry load for a handoff inside B.");
        }
        finally { tip.position = original; }
    }

    static float[,] Heights(TerrainData data)
        => data.GetHeights(0, 0, data.heightmapResolution, data.heightmapResolution);

    static void RequireHeights(TerrainData data, float[,] expected)
    {
        var actual = Heights(data);
        if (actual.GetLength(0) != expected.GetLength(0) || actual.GetLength(1) != expected.GetLength(1) ||
            !actual.Cast<float>().SequenceEqual(expected.Cast<float>()))
            throw new Exception("Unexpected change to the worksite heightmap.");
    }

    static void VerifyEpisodeMaterial(ExcavationWorksite site)
    {
        var settings = JsonUtility.FromJson<WorksiteFeeSoil.Settings>(Resources.Load<TextAsset>("WorksiteFEE/settings").text);
        settings.profiles = new[] { new WorksiteFeeSoil.Profile {
            name = "training", cohesion_pa = new[] { 0f, 60000f }, friction_deg = new[] { 15f, 45f }
        } };
        settings.unit_weight_kn_m3_range = new[] { 16f, 22f };
        string json = JsonUtility.ToJson(settings);
        void Check(int serial, float weight, float cohesion, float phi)
        {
            var soil = new WorksiteFeeSoil(site.Map, 42, serial, json);
            if (Mathf.Abs(soil.UnitWeightKnM3 - weight) > .00001f || Mathf.Abs(soil.CohesionPa - cohesion) > .01f ||
                Mathf.Abs(soil.FrictionDeg - phi) > .00001f || Mathf.Abs(soil.DensityKgM3 - weight * 1000 / settings.gravity_m_s2) > .001f)
                throw new Exception($"Unexpected material at episode {serial}: {soil.UnitWeightKnM3}, {soil.CohesionPa}, {soil.FrictionDeg}.");
        }
        Check(0, 19.7746055f, 55163.1296f, 17.2447193f);
        Check(1, 19.0164309f, 44544.4143f, 39.5942867f);
        var material = WorksiteFeeSoil.ManualMaterial.PreviewDefaults;
        material.cohesionKpa = 0f;
        material.unitWeightKnM3 = 16f;
        var low = new WorksiteFeeSoil(site.Map, 42, 0, json, material);
        material.unitWeightKnM3 = 22f;
        var high = new WorksiteFeeSoil(site.Map, 42, 0, json, material);
        var replay = new WorksiteFeeSoil(site.Map, 271, 19, json, material);
        if (Mathf.Abs(high.HorizontalLimitN(.2f) / low.HorizontalLimitN(.2f) - 22f / 16f) > .00001f ||
            Mathf.Abs(replay.UnitWeightKnM3 - 22f) > .00001f || replay.CohesionPa != 0f || replay.FrictionDeg != 30f)
            throw new Exception("Manual soil did not retain the entered material, or FEE force did not use its unit weight.");
        Debug.Log("WORKSITE FEE MATERIAL PASS");
    }

    static void VerifyZoneLayout(ExcavationWorksite site)
    {
        var map = site.Map;
        var data = map.Surface.terrainData;
        var json = System.Text.Json.Nodes.JsonNode.Parse(Resources.Load<TextAsset>("WorksiteFEE/settings").text).AsObject();
        json.Remove("zone_area_scale");
        json.Remove("zone_min_gap_m");
        json.Remove("pit_depth_scale");
        var archived = new WorksiteFeeSoil(map, 42, 0, json.ToJsonString());
        var reset = typeof(DigFillTrainingMap).GetMethod("ResetStageLayout",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
        reset.Invoke(map, new object[] {42, "scoop", 1, archived});
        Bounds oldA = map.DigZone, oldB = map.FillZone;
        var oldHeights = Heights(data).Cast<float>().ToArray();
        float oldMound = (oldHeights.Max() - .5f) * data.size.y;
        float oldPit = (.5f - oldHeights.Min()) * data.size.y;

        site.SetFeeEnabled(true);
        site.BeginStage(42, "scoop", 1, manual: true);
        var newHeights = Heights(data).Cast<float>().ToArray();
        float newMound = (newHeights.Max() - .5f) * data.size.y;
        float newPit = (.5f - newHeights.Min()) * data.size.y;
        if (Mathf.Abs(newMound - oldMound) > .025f || Mathf.Abs(newPit - 2f * oldPit) > .04f)
            throw new Exception($"Unexpected height/depth change. Mound {oldMound:F3} → {newMound:F3}, pit {oldPit:F3} → {newPit:F3}.");
        if (Mathf.Abs(map.DigZone.size.y - oldA.size.y) > .001f ||
            Mathf.Abs(map.FillZone.size.y - oldB.size.y) > .001f ||
            Mathf.Abs(map.DigZone.size.x * map.DigZone.size.z / (oldA.size.x * oldA.size.z) - 2f) > .001f ||
            Mathf.Abs(map.FillZone.size.x * map.FillZone.size.z / (oldB.size.x * oldB.size.z) - 2f) > .001f)
            throw new Exception("FEE zone areas or vertical measurement bounds are incorrect.");

        float minGap = float.PositiveInfinity;
        foreach (var (stage, phase) in new[] { ("scoop", 1), ("scoop", 5), ("dump", 1) })
            for (int seed = 1; seed <= 32; seed++)
            {
                reset.Invoke(map, new object[] {seed, stage, phase, site.Fee});
                var a = map.DigZone;
                var b = map.FillZone;
                float dx = Mathf.Max(0f, Mathf.Max(a.min.x - b.max.x, b.min.x - a.max.x));
                float dz = Mathf.Max(0f, Mathf.Max(a.min.z - b.max.z, b.min.z - a.max.z));
                float gap = Mathf.Sqrt(dx * dx + dz * dz);
                minGap = Mathf.Min(minGap, gap);
                if (gap < 1f - .0001f)
                    throw new Exception($"FEE {stage} phase {phase} gap is {gap:F3} m for seed {seed}.");
                foreach (var center in new[] {a.center, b.center})
                {
                    var offset = center - map.transform.position;
                    float radius = new Vector2(offset.x, offset.z).magnitude;
                    if (radius < 3.1f - .0001f || radius > 4.2f + .0001f)
                        throw new Exception($"FEE {stage} phase {phase} layout is outside the reach for seed {seed}.");
                }
            }
        Debug.Log($"WORKSITE FEE ZONES PASS area=2x height={oldMound:F3}->{newMound:F3} depth={oldPit:F3}->{newPit:F3} layouts=96 min_gap_m={minGap:F3}");

        var previous = System.Text.Json.Nodes.JsonNode.Parse(Resources.Load<TextAsset>("WorksiteFEE/settings").text).AsObject();
        previous.Remove("mound_radius_scale");
        var originalPile = new WorksiteFeeSoil(map, 42, 0, previous.ToJsonString());
        foreach (int seed in new[] {1, 42, 123})
        {
            reset.Invoke(map, new object[] {seed, "scoop", 5, originalPile});
            double oldVolume = map.Soil.TrainingCutRemainingM3, fill = map.Soil.TrainingFillRemainingM3;
            float oldPeak = Heights(data).Cast<float>().Max() * data.size.y;
            var cutBox = map.DigZone;
            reset.Invoke(map, new object[] {seed, "scoop", 5, site.Fee});
            double newVolume = map.Soil.TrainingCutRemainingM3;
            if (map.DigZone != cutBox || Math.Abs(map.Soil.TrainingFillRemainingM3 - fill) > 1e-6 ||
                Mathf.Abs(Heights(data).Cast<float>().Max() * data.size.y - oldPeak) > .025f ||
                newVolume < 1.30 * oldVolume || newVolume > 1.58 * oldVolume)
                throw new Exception($"Unexpected change to the A-zone mound for seed {seed}: {oldVolume:F3} → {newVolume:F3} m³.");
            Debug.Log($"WORKSITE FEE MOUND PASS seed={seed} cut_m3={oldVolume:F3}->{newVolume:F3}");
        }
    }

    // Hold depth and material constant. Pose an actual blade on a Unity Terrain patch,
    // then rotate only the blade or only the surface. References use c=2 kPa, φ=25°.
    static void VerifyContactRake(ExcavationWorksite site)
    {
        var map = site.Map;
        var settings = JsonUtility.FromJson<WorksiteFeeSoil.Settings>(Resources.Load<TextAsset>("WorksiteFEE/settings").text);
        settings.blade_width_m = .70f;
        settings.density_kg_m3 = 1600f;
        settings.gravity_m_s2 = 9.81f;
        settings.surcharge_pa = 0f;
        var seeded = new WorksiteFeeSoil(map, 42, 0, JsonUtility.ToJson(settings),
            new WorksiteFeeSoil.ManualMaterial { custom = true, frictionDeg = 25f });
        if (Math.Abs(seeded.InterfaceFrictionRad - .2245586395263672) > 1e-7 ||
            Math.Abs(seeded.FailureAngleDeg - (90 - .5 * (65 + 25 + seeded.InterfaceFrictionRad * Mathf.Rad2Deg))) > .001)
            throw new Exception("Incorrect seeded interface friction or Eq. 6-11 failure angle.");
        // Historical snapshots contain neither angle setting; replay their old solver and δ.
        var archived = System.Text.Json.Nodes.JsonNode.Parse(JsonUtility.ToJson(settings)).AsObject();
        archived.Remove("failure_angle_model");
        archived.Remove("failure_angle_reference");
        archived.Remove("interface_friction_rad_range");
        var legacy = new WorksiteFeeSoil(map, 42, 0, archived.ToJsonString(),
            new WorksiteFeeSoil.ManualMaterial { custom = true, frictionDeg = 25f });
        if (Math.Abs(legacy.InterfaceFrictionRad * 180 / Math.PI - 12) > 1e-6 ||
            Math.Abs(legacy.FailureAngleDeg - 34) > .001)
            throw new Exception("Archived material did not reproduce its fixed friction and minimum-Nγ failure angle.");
        settings.interface_friction_rad_range = new[] { 12f * Mathf.Deg2Rad, 12f * Mathf.Deg2Rad };
        settings.interface_friction_deg = 12f;
        var material = new WorksiteFeeSoil.ManualMaterial {
            custom = true, cohesionKpa = 2f, frictionDeg = 25f
        };
        var horizontal = new WorksiteFeeSoil(map, 42, 0, JsonUtility.ToJson(settings), material);
        var oldReference = System.Text.Json.Nodes.JsonNode.Parse(JsonUtility.ToJson(settings)).AsObject();
        oldReference.Remove("failure_angle_reference");
        var soil = new WorksiteFeeSoil(map, 42, 0, oldReference.ToJsonString(), material);
        var update = typeof(WorksiteFeeSoil).GetMethod("UpdateContactAngles",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)
            ?? throw new MissingMethodException(nameof(WorksiteFeeSoil), "UpdateContactAngles");
        var data = map.Surface.terrainData;
        var scale = data.heightmapScale;
        float[,] saved = data.GetHeights(92, 92, 17, 17);
        var heights = new float[17,17];
        var tip = map.Surface.transform.position + new Vector3(100 * scale.x, .5f * scale.y, 100 * scale.z);
        var plate = new GameObject("FEE rake reference plate");
        plate.SetActive(false);
        var blade = plate.AddComponent<BucketRocks>();
        blade.cuttingFrame = plate.transform;
        try
        {
            Test(35, 0, 35, 54, 1.3072054, 1.3847151, 703.7241);
            Test(55, 0, 55, 44, 1.1663653, 1.8781625, 955.9342);
            Test(75, 0, 75, 34, 1.3416480, 2.8983605, 1399.2589);
            Test(55, 20, 75, 34, 1.3416480, 2.8983605, 1289.7922);
            Test(55, -20, 35, 54, 1.3072054, 1.3847151, 885.7294);
            Test(55, 20, 75, 34, 1.3416480, 2.8983605, 955.6019, reverse: true);
            // On this uphill face Eq. 6-11 points behind the tooth in world space.
            Test(90, 62.25f, 27.75f, 0, 0, 0, 0);
            Test(90, -62.25f, 27.75f, 57.625f, 1.4881838, 1.2706122, 987.7435);
            foreach (float grade in new[] { 0f, 62.25f, -62.25f })
                Test(90, grade, 90, 26.5f, 1.7589386, 4.5521948, 2002.901, reference: horizontal);
        }
        finally
        {
            data.SetHeights(92, 92, saved);
            UnityEngine.Object.Destroy(plate);
        }

        void Test(float face, float slope, float alpha, float beta, double ng, double nc, double force,
                  bool reverse = false, WorksiteFeeSoil reference = null)
        {
            var measured = reference ?? soil;
            for (int z = 0; z < 17; ++z)
            for (int x = 0; x < 17; ++x)
                heights[z,x] = .5f + (z-8) * scale.z * Mathf.Tan(slope * Mathf.Deg2Rad) / scale.y;
            data.SetHeights(92, 92, heights);
            Vector3 faceAxis = Vector3.back * Mathf.Cos(face * Mathf.Deg2Rad) + Vector3.up * Mathf.Sin(face * Mathf.Deg2Rad);
            plate.transform.SetPositionAndRotation(tip, Quaternion.FromToRotation(Vector3.up, faceAxis));
            var direction = reverse ? Vector3.back : Vector3.forward;
            bool valid = (bool)update.Invoke(measured, new object[] {blade, tip, direction});
            float expectedSlope = reverse ? -slope : slope;
            if (beta == 0)
            {
                if (valid || measured.HasContactAngles) throw new Exception("A backward failure ray was accepted.");
                return;
            }
            // The terrain stores quantized heights; the reference plane angles are exact.
            float limit = measured.HorizontalLimitN(.2f);
            Debug.Log($"FEE_CONTACT_RAKE reverse={reverse} face_deg={face:F1} slope_deg={measured.SurfaceSlopeDeg:F3} alpha_deg={measured.ContactRakeDeg:F3} beta_deg={measured.FailureAngleDeg:F1} Ng={measured.GravityFactor:F6} Nc={measured.CohesionFactor:F6} Nq={measured.SurchargeFactor:F6} horizontal_n={limit:F3}");
            if (!valid || !measured.HasContactAngles || Mathf.Abs(measured.ContactRakeDeg-alpha) > .06f ||
                Mathf.Abs(measured.SurfaceSlopeDeg-expectedSlope) > .06f || Mathf.Abs(measured.FailureAngleDeg-beta) > .04f ||
                Math.Abs(measured.GravityFactor-ng) > .002 || Math.Abs(measured.CohesionFactor-nc) > .003 ||
                Math.Abs(measured.SurchargeFactor-2*ng) > .004 || Math.Abs(limit-force) > 2)
                throw new Exception($"Unexpected contact-angle coefficients/force at face {face}°, slope {slope}°.");
        }
    }

    static void VerifyWedgeGeometry(ExcavationWorksite site)
    {
        var map = site.Map;
        var soil = map.Soil;
        var data = map.Surface.terrainData;
        var spacing = data.heightmapScale;
        var material = new WorksiteFeeSoil.ManualMaterial { custom = true, unitWeightKnM3 = 20f };
        site.SetFeeEnabled(true);
        site.BeginStage(42, "scoop", 2, manual: true, manualMaterial: material);
        var settings = JsonUtility.FromJson<WorksiteFeeSoil.Settings>(Resources.Load<TextAsset>("WorksiteFEE/settings").text);
        settings.rake_deg = 90;
        settings.interface_friction_deg = 0;
        settings.interface_friction_rad_range = new float[] { 0, 0 };
        var rankine = new WorksiteFeeSoil(map, 42, 0, JsonUtility.ToJson(settings), material);
        if (rankine.FailureAngleDeg != 45f) throw new Exception("Incorrect frictionless Rankine failure angle.");

        var excavate = typeof(SoilParticleSettings).GetMethod("ExcavateFeeWedge",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
        var bucket = map.Bucket.GetComponentInChildren<BucketRocks>();
        const int cx = 176, cz = 184;
        var center = soil.transform.position + new Vector3(cx * spacing.x, .5f * spacing.y, cz * spacing.z);
        var cut = new Bounds(center + Vector3.left, Vector3.one * 2f); // A covers the left half of the blade.
        var fill = new Bounds(center + 3f * Vector3.right, new Vector3(2f, 3f, 2f));
        var flat = new float[data.heightmapResolution, data.heightmapResolution];
        for (int z = 0; z < flat.GetLength(0); z++)
        for (int x = 0; x < flat.GetLength(1); x++) flat[z,x] = .5f;
        const float depth = .5f, width = .75f;
        foreach (int sign in new[] { 1, -1 })
        {
            soil.ResetTrainingEpisode(cut, fill, flat);
            var before = Heights(data);
            var toe = center + Vector3.up * ((before[cz,cx] - .5f) * spacing.y - depth);
            var args = new object[] { bucket, toe, sign * Vector3.forward, depth, width, rankine.FailureAngleDeg, 0f, float.PositiveInfinity };
            double removed = (double)excavate.Invoke(soil, args);
            var after = Heights(data);
            float Drop(int x, int z) => (before[z,x] - after[z,x]) * spacing.y;
            double integrated = 0;
            for (int z = 0; z < flat.GetLength(0); z++)
            for (int x = 0; x < flat.GetLength(1); x++) integrated += Drop(x,z) * (double)spacing.x * spacing.z;
            // The old 3x3 patch ends one sample beyond the tooth. Check the next two samples.
            float farDrop = Drop(cx, cz + sign * 2);
            if (Math.Abs(farDrop - (depth - 2f * spacing.z)) > .001 ||
                Math.Abs(Drop(cx, cz + sign * 3) - (depth - 3f * spacing.z)) > .001 ||
                Drop(cx, cz - sign * 2) != 0 || Drop(cx + 4, cz + sign * 2) != 0)
                throw new Exception($"Wedge {sign}: incorrect slope, back or flank.");
            var grains = UnityEngine.Object.FindObjectsByType<RockObjectDetector>().Where(g => g.manager == soil).ToArray();
            double grainVolume = grains.Sum(g => g.VolumeM3);
            double observedMass = grains.Sum(g => (double)g.GetComponent<Rigidbody>().mass);
            if (Math.Abs(removed - .5 * width * depth * depth) > .00015 ||
                Math.Abs(integrated - removed) > 1e-6 || Math.Abs(soil.TrainingEmittedM3 - removed) > 1e-6 ||
                Math.Abs(grainVolume - removed) > 1e-6 || Math.Abs(observedMass - removed * site.Fee.DensityKgM3) > .001 ||
                Math.Abs(soil.TrainingInsideCutM3 - .5 * removed) > 1e-5 ||
                Math.Abs(soil.TrainingOutsideCutM3 - .5 * removed) > 1e-5 || Math.Abs(soil.TerrainCutVolume - .5 * removed) > 1e-5)
                throw new Exception($"Wedge {sign}: material balance failed. heightmap={integrated}, grains={grainVolume}, A={soil.TrainingInsideCutM3}.");
            if ((double)excavate.Invoke(soil, args) != 0 || soil.TrainingDugCount != grains.Length)
                throw new Exception("Revisiting the same failed wedge emitted soil twice.");
            if (Math.Abs(soil.TerrainFillVolume) > 1e-8) throw new Exception("Airborne grains counted as B fill.");
            double expectedFill = 0;
            foreach (var grain in grains)
            {
                // In the reverse pass deposit the first grain entirely outside B.
                bool outside = sign < 0 && grain == grains[0];
                grain.transform.position = fill.center + (outside ? 4f * Vector3.forward : Vector3.zero);
                soil.OnRockTerrainCollision(grain.gameObject);
                if (outside && Math.Abs(soil.TerrainFillVolume) > 1e-8)
                    throw new Exception("An outside deposit counted as B fill.");
                if (!outside) expectedFill += grain.VolumeM3;
            }
            double fillTolerance = 9 * spacing.x * spacing.z * spacing.y / 32766 * grains.Length;
            if (grains.Any(g => g && g.gameObject.activeSelf) || Math.Abs(soil.TerrainFillVolume - expectedFill) > fillTolerance)
                throw new Exception($"Fractional grains returned {soil.TerrainFillVolume:F6} m³ to B, expected {expectedFill:F6} m³.");
            Debug.Log($"FEE_WEDGE_GEOMETRY dir={sign} ahead_m={2 * spacing.z:F3} drop_m={farDrop:F3} reach_sample_m={3 * spacing.z:F3} " +
                      $"heightmap_l={1000 * integrated:F3} grains_l={1000 * grainVolume:F3} grains_kg={observedMass:F3} A_l={1000 * soil.TrainingInsideCutM3:F3} B_l={1000 * soil.TerrainFillVolume:F3}");
            var patch = typeof(SoilParticleSettings).GetMethod("TryChangeTrainingHeight",
                System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
            double cutBefore = soil.TrainingInsideCutM3;
            var recut = new object[] { fill.center, -(float)(soil.TerrainFillVolume + .010), false };
            if (!(bool)patch.Invoke(soil, recut) || Math.Abs(soil.TerrainFillVolume + .010) > .0001 || soil.TrainingInsideCutM3 != cutBefore)
                throw new Exception("Re-excavating below B's initial surface must produce negative net fill and zero additional A cut.");
            Debug.Log($"FEE_PREVIEW_VOLUME_TEST B_after_recut_l={1000*soil.TerrainFillVolume:F3} A_l={1000*soil.TrainingInsideCutM3:F3}");
        }

        // A 45° world-space failure ray extends farther through an ascending
        // bank than through flat soil at the same initial depth.
        var bank = (float[,])flat.Clone();
        for (int z = cz; z <= cz + 8; ++z)
        for (int x = cx - 5; x <= cx + 5; ++x)
            bank[z,x] += .5f * (z-cz) * spacing.z / spacing.y;
        soil.ResetTrainingEpisode(cut, fill, bank);
        var bankBefore = Heights(data);
        float bankDepth = 1.6f * spacing.z;
        var bankToe = center + Vector3.up * ((bankBefore[cz,cx] - .5f) * spacing.y - bankDepth);
        var bankArgs = new object[] { bucket, bankToe, Vector3.forward, bankDepth, width, 45f, 0f, float.PositiveInfinity };
        double bankRemoved = (double)excavate.Invoke(soil, bankArgs);
        var bankAfter = Heights(data);
        if (bankRemoved <= 0 || bankAfter[cz+3,cx] >= bankBefore[cz+3,cx] || bankAfter[cz+5,cx] != bankBefore[cz+5,cx])
            throw new Exception("The horizontal failure plane did not stop at the actual bank surface.");
        Debug.Log($"FEE_HORIZONTAL_BANK_PASS removed_l={bankRemoved * 1000:F3}");

        // The 6.12 mm front footprint fits between two of the 15.625 mm subcolumn centers.
        // Its prism volume should be recovered at all offsets, and only on the first pass.
        const float narrowDepth = .07f, steepBeta = 85f;
        double narrowVolume = .5 * width * narrowDepth * narrowDepth / Math.Tan(steepBeta * Math.PI / 180);
        double quantization = 7 * spacing.x * spacing.z * spacing.y / 32766;
        foreach (int sign in new[] { 1, -1 })
        foreach (float offset in new[] { 0f, .005f, .012f })
        {
            soil.ResetTrainingEpisode(cut, fill, flat);
            float surface = soil.transform.position.y + data.GetHeight(cx, cz);
            var toe = new Vector3(center.x, surface - narrowDepth, center.z + offset);
            var args = new object[] { bucket, toe, sign * Vector3.forward, narrowDepth, width, steepBeta, 0f, float.PositiveInfinity };
            double first = (double)excavate.Invoke(soil, args);
            double second = (double)excavate.Invoke(soil, args);
            Debug.Log($"FEE_NARROW_WEDGE dir={sign} offset_m={offset:F3} first_l={1000*first:F4} second_l={1000*second:F4}");
            if (Math.Abs(first - narrowVolume) > quantization || second != 0 || Math.Abs(soil.TrainingEmittedM3 - first) > 1e-6)
                throw new Exception("A narrow FEE wedge lost volume or emitted twice as the tooth moved within a subcolumn.");
        }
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
        bool released = false, stopped = false, passed = true, heldAngles = false;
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
                if (trial < 0) { VerifyEpisodeMaterial(site); VerifyZoneLayout(site); VerifyContactRake(site); VerifyWedgeGeometry(site); Time.timeScale = 5; trial = mound; BeginCut(); return; }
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
                    heldAngles |= site.Fee.HasContactAngles && Mathf.Abs(site.Fee.ContactRakeDeg - 75f) < .2f &&
                        Mathf.Abs(site.Fee.SurfaceSlopeDeg) < .2f && site.Fee.AddedShearN == 0f;
                    if (t < 2) return;
                    passed &= heldPeak > 100f && heldAngles && soil.TrainingDugCount == 0;
                    Debug.Log($"FEE_FLAT_HOLD seed=1 stationary_angles={heldAngles} grains={soil.TrainingDugCount} peak_edge_n={heldPeak:F0}");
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
                // The enlarged A can cover part of the fixed seed-1 stroke. The
                // separate sled stays entirely outside and still verifies that boundary.
                bool cutExpectedZone = trial == mound ? inside > 0 : outside > 0;
                if (trial == scrape) cutExpectedZone &= inside == 0;
                passed &= soil.TrainingDugCount > 0 && maxDrop > .001f && cutExpectedZone;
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
                // Test material strength on a ~31° bank where the vertical sled's failure ray
                // points forward for both soils. VerifyContactRake tests the rejected ~62° bank.
                float height = fixture ? (Mathf.Abs(p.x-center.x) < 1.2f && p.z-center.z < 1.5f ?
                    .38f * Mathf.Clamp01((p.z - center.z) / .64f) : 0f) : .8f * Mathf.Max(0, 1 - d/1.35f);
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
                    VerifyDumpReward(site, Checkpoint("dump"));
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
                if (Math.Abs(removed - site.Map.Soil.TrainingEmittedM3) > .000001)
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
