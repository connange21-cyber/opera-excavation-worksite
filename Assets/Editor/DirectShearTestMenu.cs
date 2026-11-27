using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class DirectShearTestMenu
{
    const string Menu = "OPERA/Open Direct Shear Test";

    [MenuItem(Menu)]
    static void Open()
    {
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        EditorSceneManager.OpenScene("Assets/Scenes/DirectShearTest.unity");
        var bench = Object.FindFirstObjectByType<ZX120DirectShearBench>();
        if (bench) Selection.activeGameObject = bench.gameObject;
    }

    [MenuItem(Menu, true)]
    static bool CanOpen() => !EditorApplication.isPlayingOrWillChangePlaymode;
}
