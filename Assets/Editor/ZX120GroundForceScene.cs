using System;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;
using Object = UnityEngine.Object;

public static class ZX120GroundForceScene
{
    public const string ScenePath = "Assets/Scenes/GroundContactForceTest.unity";
    const string Materials = "Assets/Other 3rd Party Series/Materials/";

    [MenuItem("Tools/OperaSim/Open ground contact force test")]
    static void Open()
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode) return;
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        EditorSceneManager.OpenScene(ScenePath);
    }

    [MenuItem("Tools/OperaSim/Open ground contact force test", true)]
    static bool CanOpen() => !EditorApplication.isPlayingOrWillChangePlaymode;

    // Generates the distributed .unity asset in an isolated batch copy.
    public static void GenerateForBatch()
    {
        if (!Application.isBatchMode) throw new InvalidOperationException("Generate the test scene in batch mode.");
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>("Assets/Prefab/zx120.prefab");
        if (!prefab) throw new InvalidOperationException("ZX120 prefab is missing.");
        var machine = (GameObject)PrefabUtility.InstantiatePrefab(prefab, scene);
        machine.name = "zx120";
        machine.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
        machine.SetActive(false);
        PrefabUtility.RecordPrefabInstancePropertyModifications(machine.transform);
        PrefabUtility.RecordPrefabInstancePropertyModifications(machine);

        var grey = LoadMaterial("grey");
        var pale = LoadMaterial("LightGrey");
        var teal = LoadMaterial("Teal");
        var white = LoadMaterial("White");
        var rig = new GameObject("Test fixtures");
        Box("Floor", rig.transform, new Vector3(0, -1.76f, 2), new Vector3(54, 0.2f, 54), pale, false);
        Box("Fixed chassis stand", rig.transform, new Vector3(0, -0.83f, -0.1f), new Vector3(3.4f, 1.66f, 4.35f), grey, false);
        var pad = Box("Force plate", null, new Vector3(0, 0.25f, 5.8f), new Vector3(7, 0.3f, 8), teal, true);
        var plate = pad.AddComponent<GroundForcePlate>();
        // The markings and supports follow the calibrated plate without adding contacts.
        foreach (var side in new[] { -1, 1 })
        {
            Box("Plate edge", pad.transform, new Vector3(0.487f * side, 0.502f, 0), new Vector3(0.008f, 0.006f, 0.965f), white, false);
            foreach (var end in new[] { -1, 1 })
                Box("Plate support", pad.transform, new Vector3(0.43f * side, -6.5f, 0.43f * end), new Vector3(0.055f, 12, 0.05f), grey, false);
        }
        var bench = new GameObject("Ground force test").AddComponent<ZX120GroundForceBench>();
        bench.machine = machine;
        bench.plate = plate;

        var camera = new GameObject("Test camera").AddComponent<Camera>();
        camera.tag = "MainCamera";
        camera.orthographic = true;
        camera.orthographicSize = 4.75f;
        camera.nearClipPlane = 0.1f;
        camera.farClipPlane = 90;
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = new Color(0.69f, 0.76f, 0.80f);
        camera.transform.position = new Vector3(15, 6, 5.6f);
        camera.transform.LookAt(new Vector3(0, 1.9f, 2.0f));
        camera.gameObject.AddComponent<AudioListener>();
        var sun = new GameObject("Directional light").AddComponent<Light>();
        sun.type = LightType.Directional;
        sun.intensity = 1.15f;
        sun.shadows = LightShadows.Soft;
        sun.transform.rotation = Quaternion.Euler(42, -42, 0);
        sun.color = new Color(1f, 0.97f, 0.92f);
        RenderSettings.sun = sun;
        RenderSettings.ambientMode = AmbientMode.Flat;
        RenderSettings.ambientLight = new Color(0.62f, 0.68f, 0.73f);
        if (!EditorSceneManager.SaveScene(scene, ScenePath))
            throw new InvalidOperationException("Could not save the ground contact force scene.");
    }

    static Material LoadMaterial(string name)
    {
        var material = AssetDatabase.LoadAssetAtPath<Material>(Materials + name + ".mat");
        if (!material) throw new InvalidOperationException("Missing fixture material " + name);
        return material;
    }

    static GameObject Box(string name, Transform parent, Vector3 position, Vector3 scale, Material material, bool hasCollider)
    {
        var box = GameObject.CreatePrimitive(PrimitiveType.Cube);
        box.name = name;
        box.transform.SetParent(parent, false);
        box.transform.localPosition = position;
        box.transform.localScale = scale;
        box.GetComponent<MeshRenderer>().sharedMaterial = material;
        if (!hasCollider) Object.DestroyImmediate(box.GetComponent<BoxCollider>());
        return box;
    }
}
