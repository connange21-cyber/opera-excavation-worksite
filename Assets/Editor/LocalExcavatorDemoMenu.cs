using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using Unity.Robotics.ROSTCPConnector;

public static class LocalExcavatorDemoMenu
{
    [MenuItem("Tools/OperaSim/Run local excavator demo")]
    public static void Run()
    {
        if (EditorApplication.isPlaying) return;
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        EditorSceneManager.OpenScene("Assets/Scenes/SimpleScene.unity");
        var connection = ROSConnection.GetOrCreateInstance();
        connection.ConnectOnStart = false;
        connection.ShowHud = false;
        foreach (string name in new[] { "zx200", "c120", "ic120", "c30r" })
        {
            var otherMachine = GameObject.Find(name);
            if (otherMachine) otherMachine.SetActive(false);
        }
        foreach (var terrain in Object.FindObjectsByType<Terrain>(FindObjectsSortMode.None))
        {
            // Keep runtime height changes away from the original TerrainData asset.
            terrain.terrainData = Object.Instantiate(terrain.terrainData);
            var collider = terrain.GetComponent<TerrainCollider>();
            if (collider) collider.terrainData = terrain.terrainData;
        }
        new GameObject("Local demonstration controls").AddComponent<LocalExcavatorDemo>();
        EditorApplication.isPlaying = true;
    }
}
