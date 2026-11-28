using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

public static class BucketCuttingZoneChecks
{
    [InitializeOnLoadMethod]
    static void AfterCompile() => EditorApplication.delayCall += Run;

    public static void Run()
    {
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>("Assets/Prefab/zx120.prefab");
        var configured = prefab.GetComponentInChildren<BucketRocks>(true);
        Require(configured.restrictToCuttingZone && configured.cuttingFrame,
            "ZX120 must restrict excavation to the cutting teeth by default.");
        Require(configured.additionalCuttingZones.Length == 0, "There must be no additional cutting zones.");
        var tip = configured.cuttingFrame.Find("bucket_end_link");
        Require(tip && configured.IsCuttingPoint(tip.position), "The bucket tooth marker must still excavate.");
        Require(!configured.IsCuttingPoint(configured.cuttingFrame.TransformPoint(new Vector3(0, 0.35f, -0.6f))),
            "The rear wall must support the excavator without excavating.");
        var collider = configured.GetComponentInChildren<MeshCollider>(true);
        Require(collider && collider.enabled && !collider.isTrigger, "Keep the physical bucket collider enabled.");

        var bounds = new Bounds();
        bool first = true;
        var meshBounds = collider.sharedMesh.bounds;
        for (int x = -1; x <= 1; x += 2)
        for (int y = -1; y <= 1; y += 2)
        for (int z = -1; z <= 1; z += 2)
        {
            var corner = meshBounds.center + Vector3.Scale(meshBounds.extents, new Vector3(x, y, z));
            var local = configured.cuttingFrame.InverseTransformPoint(collider.transform.TransformPoint(corner));
            if (first) { bounds = new Bounds(local, Vector3.zero); first = false; }
            else bounds.Encapsulate(local);
        }
        Require(bounds.max.y > 1.1f && bounds.min.z < -0.4f,
            "The imported mesh must have a cutting lip and a rear wall.");

        var preview = EditorSceneManager.NewPreviewScene();
        try
        {
            var root = (GameObject)PrefabUtility.InstantiatePrefab(prefab, preview);
            root.transform.SetPositionAndRotation(new Vector3(23, -4, 17), Quaternion.Euler(15, 90, 35));
            root.transform.localScale = new Vector3(0.7f, 1.2f, 1);
            var probe = root.GetComponentInChildren<BucketRocks>(true);
            var frame = probe.cuttingFrame;
            Require(probe.IsCuttingPoint(frame.TransformPoint(new Vector3(0, 1.23f, 0))),
                "A rotated and translated cutting lip must still excavate.");
            // Measured on the ZX120 bucket mesh in the cutting frame.
            Require(!probe.IsCuttingPoint(frame.TransformPoint(new Vector3(-0.347f, 0.795f, -0.088f))),
                "The left edge of the opening must not excavate.");
            Require(!probe.IsCuttingPoint(frame.TransformPoint(new Vector3(0.343f, 0.797f, -0.086f))),
                "The right edge of the opening must not excavate.");
            Require(!probe.IsCuttingPoint(frame.TransformPoint(new Vector3(0.097f, 0.071f, -0.056f))),
                "The upper edge of the opening must not excavate.");
            Require(!probe.IsCuttingPoint(frame.TransformPoint(new Vector3(0, 0.6f, -0.075f))),
                "The clear centre of the opening is outside the cutting zone.");
            Require(!probe.IsCuttingPoint(frame.TransformPoint(new Vector3(0.32f, 0.81f, -0.42f))),
                "The side wall behind the rim must not excavate.");
            Require(!probe.IsCuttingPoint(frame.TransformPoint(new Vector3(0.32f, 0.87f, -0.487f))),
                "The back must support the excavator during a pivot.");
            Require(!probe.IsCuttingPoint(frame.TransformPoint(new Vector3(0, 0.04f, -0.43f))),
                "The rear portion behind the upper lip must not excavate.");
            Require(!probe.IsCuttingPoint(frame.TransformPoint(new Vector3(0.343f, 0.60f, -0.75f))),
                "The side wall behind the opening must not excavate.");
            Require(!probe.IsCuttingPoint(frame.TransformPoint(new Vector3(0, 0.35f, -0.6f))),
                "A rotated and translated rear wall must remain blocked.");
            Require(!probe.IsCuttingPoint(frame.TransformPoint(new Vector3(0.6f, 1.1f, 0))),
                "Contacts outside the cutting width must remain blocked.");
            Vector3 Inward(Vector3 local) => frame.worldToLocalMatrix.transpose.MultiplyVector(local).normalized;
            Vector3 heel = frame.TransformPoint(new Vector3(0f, .46f, -.777f));
            Require(probe.IsRearContact(heel, Inward(Vector3.forward)),
                "A terrain contact on the measured rear heel must count after rotation and scaling.");
            Require(probe.IsRearContact(frame.TransformPoint(new Vector3(.32f,.87f,-.487f)), Inward(new Vector3(0,-1,1))),
                "The sloping rear plate behind the teeth must also count.");
            Require(!probe.IsRearContact(frame.TransformPoint(new Vector3(0,1.23f,0)), Inward(Vector3.forward)) &&
                    !probe.IsRearContact(frame.TransformPoint(new Vector3(0,.60f,-.075f)), Inward(Vector3.forward)),
                "Teeth and the convex face over the empty mouth must not count as rear contact.");
            Require(!probe.IsRearContact(frame.TransformPoint(new Vector3(.34f,.46f,-.777f)), Inward(Vector3.left)),
                "Side loading at the rear rim must not count as rear support.");
            probe.restrictToCuttingZone = false;
            Require(probe.IsCuttingPoint(frame.TransformPoint(new Vector3(0, 0.35f, -0.6f))),
                "Unconfigured machine prefabs must keep their existing behavior.");
        }
        finally { EditorSceneManager.ClosePreviewScene(preview); }

        var report = $"PASS {DateTime.Now:O}\nZX120 excavates at the cutting teeth only and keeps the rear wall as a physical support.\nImported bucket bounds in cutting frame: {bounds}\n";
        File.WriteAllText(Path.Combine(Application.dataPath, "../BucketCuttingZone-checks.txt"), report);
        Debug.Log("BUCKET_CUTTING_CHECKS " + report);
    }

    static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException("Bucket cutting filter check failed: " + message);
    }
}
