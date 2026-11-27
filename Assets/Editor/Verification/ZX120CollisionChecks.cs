using System;
using System.IO;
using UnityEditor;
using UnityEngine;

public static class ZX120CollisionChecks
{
    [InitializeOnLoadMethod]
    static void AfterCompile() => EditorApplication.delayCall += Run;

    public static void Run()
    {
        var path = AssetDatabase.GUIDToAssetPath("9302ce2cde7c5aa4ca51008b4638579a");
        var script = AssetDatabase.LoadAssetAtPath<MonoScript>(path);
        Require(script && script.GetClass() == typeof(CustomCollisionZX120),
            "The existing collision script GUID must resolve to its MonoBehaviour class.");
        var root = AssetDatabase.LoadAssetAtPath<GameObject>("Assets/Prefab/zx120.prefab");
        Require(root.GetComponent<CustomCollisionZX120>(), "ZX120 must load its collision filter component.");
        var arm = root.transform.Find("base_link/body_link/boom_link/arm_link/Collisions");
        var bucket = root.transform.Find("base_link/body_link/boom_link/arm_link/bucket_link/bucket_inner");
        Require(arm && bucket, "The original arm and bucket collision paths must exist.");
        Require(arm.GetComponentsInChildren<Collider>(true).Length > 0
            && bucket.GetComponentsInChildren<Collider>(true).Length > 0,
            "Both sides of the self-collision exclusion must contain colliders.");
        var report = $"PASS {DateTime.Now:O}\nExisting GUID resolves, prefab component loads, arm/bucket collider paths exist.\n";
        File.WriteAllText(Path.Combine(Application.dataPath, "../ZX120Collision-checks.txt"), report);
        Debug.Log("ZX120_COLLISION_CHECKS " + report);
    }

    static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException("ZX120 collision check failed: " + message);
    }
}
