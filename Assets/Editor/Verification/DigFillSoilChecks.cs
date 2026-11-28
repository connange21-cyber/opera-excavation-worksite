using System;
using System.Reflection;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

public static class DigFillSoilChecks
{
    public static void Run()
    {
        if (Application.isPlaying) throw new InvalidOperationException("Run this terrain check in Edit Mode.");
        var preview = EditorSceneManager.NewPreviewScene();
        var data = new TerrainData { heightmapResolution = 65, size = new Vector3(8, 4, 16) };
        try
        {
            var ground = new GameObject("Scratch training terrain");
            SceneManager.MoveGameObjectToScene(ground, preview);
            ground.transform.position = new Vector3(19.25f, -3f, 30.5f);
            ground.AddComponent<Terrain>().terrainData = data;
            var soil = ground.AddComponent<SoilParticleSettings>();
            var initial = new float[65,65];
            for (int z = 0; z < 65; z++)
            for (int x = 0; x < 65; x++) initial[z,x] = 0.5f;
            data.SetHeights(0, 0, initial);
            var boxSize = new Vector3(2, 0.15f, 2);
            var source = new Bounds(ground.transform.position + new Vector3(2, 2, 4), boxSize);
            var destination = new Bounds(ground.transform.position + new Vector3(5, 2, 9), boxSize);
            soil.ConfigureTraining(source, destination);

            var change = typeof(SoilParticleSettings).GetMethod("TryChangeTrainingHeight",
                BindingFlags.NonPublic | BindingFlags.Instance);
            bool ChangeHeight(Vector3 point, float volume)
            {
                var args = new object[] { point, volume, false };
                return (bool)change.Invoke(soil, args);
            }

            void CheckVolumes(double cut, double fill, string step)
            {
                // Unity quantizes heights on writes. This tolerance allows a quantization step per patch.
                Near(soil.TerrainCutVolume, cut, step + " (cut)", 0.00007);
                Near(soil.TerrainFillVolume, fill, step + " (fill)", 0.00007);
            }

            const float amount = 0.00703125f; // 0.025 m over nine 0.125 m × 0.25 m samples.
            double baseline = GroundVolume(data);
            var outside = ground.transform.position + new Vector3(4, 2, 6);
            CheckVolumes(0, 0, "Initial ground");
            Require(ChangeHeight(outside, -amount), "Outside excavation failed.");
            CheckVolumes(0, 0, "Outside excavation");
            Require(ChangeHeight(destination.center, amount), "Fill from outside excavation failed.");
            CheckVolumes(0, amount, "Fill from outside excavation");
            Require(ChangeHeight(destination.center, -amount), "Re-excavating B failed.");
            CheckVolumes(0, 0, "Fill removed");
            Require(ChangeHeight(outside, amount), "Outside refill failed.");

            Require(ChangeHeight(source.center, -amount), "Excavating A failed.");
            Require(ChangeHeight(destination.center, amount), "Filling B failed.");
            CheckVolumes(amount, amount, "A cut and B fill");
            Near((soil.TerrainCutVolume + soil.TerrainFillVolume) / 0.075, 2 * amount / 0.075,
                "Normalized two-box score", 0.002);
            Near(GroundVolume(data), baseline, "Conserved transferred volume", 0.00014);
            Require(ChangeHeight(source.center + Vector3.right * 0.5f, amount), "Refilling A failed.");
            CheckVolumes(0, amount, "Refill elsewhere in A offsets the earlier cut");

            soil.ResetTrainingEpisode();
            Require(ChangeHeight(source.center, amount), "Could not build up the cut zone.");
            CheckVolumes(-amount, 0, "Filling A alone is a penalty");
            Require(ChangeHeight(destination.center, -amount), "Could not excavate the fill zone.");
            CheckVolumes(-amount, -amount, "Filling A and cutting B");
            Near((soil.TerrainCutVolume + soil.TerrainFillVolume) / 0.075, -2 * amount / 0.075,
                "Both penalties add", 0.002);

            soil.ResetTrainingEpisode();
            var corner = source.center + new Vector3(1, 0, 1);
            Require(ChangeHeight(corner, -amount), "A boundary cut failed.");
            CheckVolumes(amount / 4, 0, "Quarter of the patch inside A");
            var edge = destination.center + Vector3.right;
            Require(ChangeHeight(edge, amount), "B boundary fill failed.");
            CheckVolumes(amount / 4, amount / 2, "Half of the patch inside B");

            soil.ResetTrainingEpisode();
            const double patchArea = 9 * 0.125 * 0.25;
            double cappedVolume = patchArea * boxSize.y / 2;
            Require(ChangeHeight(source.center, -8 * amount) && ChangeHeight(destination.center, 8 * amount),
                "Changing terrain beyond the vertical scoring boxes failed.");
            CheckVolumes(cappedVolume, cappedVolume, "Box floor and ceiling");
            Require(ChangeHeight(source.center, -amount) && ChangeHeight(destination.center, amount),
                "Changing terrain already beyond the boxes failed.");
            CheckVolumes(cappedVolume, cappedVolume, "Work below A and above B");
            Require(!ChangeHeight(source.center, -1) && !ChangeHeight(destination.center, 1),
                "Terrain height limits were exceeded.");
            CheckVolumes(cappedVolume, cappedVolume, "Rejected changes");

            // Compare the accumulated score to the actual heightmap after several small, quantized edits.
            soil.ResetTrainingEpisode();
            float startingHeight = data.GetHeights(16, 16, 1, 1)[0, 0];
            for (int edit = 0; edit < 30; edit++)
                Require(ChangeHeight(source.center, -0.000381f), "Repeated small cut failed.");
            float currentHeight = data.GetHeights(16, 16, 1, 1)[0, 0];
            double measuredCut = (startingHeight - currentHeight) * data.size.y * patchArea;
            Near(soil.TerrainCutVolume, measuredCut, "Score follows stored terrain heights", 0.000001);

            soil.ResetTrainingEpisode();
            CheckVolumes(0, 0, "Episode reset");
            Near(GroundVolume(data), baseline, "Episode reset restored terrain", 0.00001);

            // Mixed soil must preserve its A-origin fraction through a deposit, overlay and re-excavation.
            var patch = typeof(SoilParticleSettings).GetMethod("ChangeTrainingPatch", BindingFlags.NonPublic | BindingFlags.Instance);
            double Patch(Vector3 point, float volume, double aFraction, bool wasCarried)
            {
                var args = new object[] { point, volume, wasCarried, false, 0d, aFraction };
                Require((bool)patch.Invoke(soil, args), "Source ledger patch rejected.");
                return (double)args[4];
            }
            Patch(destination.center, amount, .75, true);
            double retained = soil.TrainingRetainedCutSourceM3;
            Near(retained, amount * .75, "A-origin fraction in B", .00007);
            Patch(destination.center, amount, 0, false);
            Near(Patch(destination.center, -amount, 0, false), 0, "Overburden is not A soil", .012);
            Near(soil.TrainingRetainedCutSourceM3, retained, "A-origin underneath is still in B", .00007);
            Near(Patch(destination.center, -amount, 0, false), .75, "Re-excavated B retains the A fraction", .012);
            Near(soil.TrainingRetainedCutSourceM3, 0, "Re-excavation removes B credit", .00007);
            Patch(source.center, amount, 0, true);
            Near(Patch(source.center, -amount, 0, false), 0, "Foreign soil in A does not become A soil", .012);
            soil.ResetTrainingEpisode();
            Near(soil.TrainingRetainedCutSourceM3, 0, "Episode reset clears A-origin stock", .000001);
            Debug.Log("PASS DigFill signed cut and fill box volumes, boundaries, recomputed heights and episode reset.");
        }
        finally
        {
            EditorSceneManager.ClosePreviewScene(preview);
            UnityEngine.Object.DestroyImmediate(data);
        }
    }

    private static double GroundVolume(TerrainData data)
    {
        int res = data.heightmapResolution;
        double sum = 0;
        foreach (float height in data.GetHeights(0, 0, res, res)) sum += height;
        var scale = data.heightmapScale;
        return sum * scale.x * scale.y * scale.z;
    }

    private static void Near(double actual, double expected, string message, double tolerance)
    {
        Require(Math.Abs(actual - expected) <= tolerance, $"{message}: expected {expected:G9}, got {actual:G9}.");
    }

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }
}
