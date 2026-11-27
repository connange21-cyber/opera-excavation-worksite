using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

[CustomEditor(typeof(PivotDriveNavigation))]
public sealed class PivotDriveNavigationEditor : Editor
{
    const string ScenePath = "Assets/Scenes/PivotDriveFlat.unity";

    [MenuItem("Tools/OperaSim/Open pivot and drive map")]
    static void OpenMap()
    {
        var scene = SceneManager.GetActiveScene();
        if (scene.path != ScenePath)
        {
            if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
            scene = EditorSceneManager.OpenScene(ScenePath);
        }
        foreach (var root in scene.GetRootGameObjects())
        {
            if (!root.TryGetComponent<PivotDriveNavigation>(out _)) continue;
            Selection.activeGameObject = root;
            break;
        }
    }

    [MenuItem("Tools/OperaSim/Open pivot and drive map", true)]
    static bool CanOpenMap() => !EditorApplication.isPlayingOrWillChangePlaymode;

    public override void OnInspectorGUI()
    {
        serializedObject.Update();
        using (new EditorGUI.DisabledScope(EditorApplication.isPlayingOrWillChangePlaymode))
        {
            var modeProperty = serializedObject.FindProperty("runMode");
            EditorGUILayout.PropertyField(modeProperty, new GUIContent("실행 모드"));
            var mode = (PivotDriveNavigation.RunMode)modeProperty.intValue;
            bool manager = mode == PivotDriveNavigation.RunMode.ManagerTrain || mode == PivotDriveNavigation.RunMode.ManagerEvaluate;
            EditorGUILayout.PropertyField(serializedObject.FindProperty("machinePrefab"), new GUIContent("굴착기"));
            EditorGUILayout.PropertyField(serializedObject.FindProperty("ground"), new GUIContent("지면"));
            EditorGUILayout.PropertyField(serializedObject.FindProperty("spawn"), new GUIContent("출발점"));
            EditorGUILayout.PropertyField(serializedObject.FindProperty("goal"), new GUIContent("목표점 (Goal)"));
            var randomGoal = serializedObject.FindProperty("randomizeGoalOnPlay");
            EditorGUILayout.PropertyField(randomGoal, new GUIContent("재생할 때 목표 무작위", "끄면 씬에 배치한 Goal을 사용합니다."));
            var axisOnly = serializedObject.FindProperty("limitRandomDriveGoalToAxis");
            if (mode == PivotDriveNavigation.RunMode.DriveOnly && randomGoal.boolValue)
                EditorGUILayout.PropertyField(axisOnly, new GUIContent("목표를 전후축으로 제한", "켜면 정면 또는 후방에만 목표를 뽑습니다."));
            EditorGUILayout.Space();
            if (mode != PivotDriveNavigation.RunMode.DriveOnly)
                DrawCheckpoint("pivotPolicyPath", "회전 정책 → 붐·암·버킷·스윙", "pivot-policy.bin", "PivotRuns");
            if (mode != PivotDriveNavigation.RunMode.PivotOnly)
                DrawCheckpoint("drivePolicyPath", "주행 정책 → 궤도 전진·후진·제동", "drive-policy.bin", "DriveRuns");

            if (manager)
            {
                bool train = mode == PivotDriveNavigation.RunMode.ManagerTrain;
                EditorGUILayout.Space();
                DrawCheckpoint("managerPolicyPath", train ? "상위 정책 (새 학습은 비워 두기)" : "평가할 상위 정책",
                    "manager-policy.bin", "PivotDriveManagerRuns");
                EditorGUILayout.PropertyField(serializedObject.FindProperty("managerEpisodes"),
                    new GUIContent(train ? "누적 목표 에피소드" : "평가 에피소드 수"));
                EditorGUILayout.IntSlider(serializedObject.FindProperty("managerAreas"), 1, StraightDriveTraining.MaxAreas, "병렬 작업장");
                EditorGUILayout.PropertyField(serializedObject.FindProperty("managerEpisodeSeconds"), new GUIContent("회차당 시뮬레이션 시간 (초)"));
                EditorGUILayout.PropertyField(serializedObject.FindProperty("managerSeed"), new GUIContent("시드"));
                if (train)
                    EditorGUILayout.PropertyField(serializedObject.FindProperty("managerTimeScale"), new GUIContent("학습 배속"));
            }

            string instructions = (mode, randomGoal.boolValue) switch
            {
                (PivotDriveNavigation.RunMode.ManagerTrain, _) => "재생을 누르면 38개 관측값으로 주행·회전을 고르는 상위 PPO를 학습합니다. 기존 두 하위 정책을 모두 선택하세요. 목표에 정차하면 +10점을 1회 받습니다.",
                (PivotDriveNavigation.RunMode.ManagerEvaluate, _) => "기존 주행·회전 파일과 학습한 상위 정책 파일을 선택하고 재생하세요. 상위 정책이 선택한 기술을 굴착기가 실행합니다.",
                (PivotDriveNavigation.RunMode.DriveOnly, true) when axisOnly.boolValue => "출발점의 정면 또는 후방 3~10m에 주행 목표를 뽑습니다.",
                (PivotDriveNavigation.RunMode.DriveOnly, true) => "360° 전 방향에서 거리 3~10m의 목표를 뽑습니다. 주행 정책은 전진·후진·제동으로 이 목표를 향해 움직입니다.",
                (PivotDriveNavigation.RunMode.PivotOnly, true) => "재생할 때마다 좌우 3~180° 중 목표 방향을 뽑습니다. 반경 10m의 Goal이 방향을 표시합니다.",
                (_, true) => "재생할 때마다 전 방향에서 3~10m 떨어진 목표를 뽑습니다. 방향 정렬이 필요하면 회전한 뒤 주행합니다.",
                (PivotDriveNavigation.RunMode.DriveOnly, false) => "Goal을 원하는 위치에 배치하세요. 주행과 정차 판정에 그 지점을 그대로 사용합니다.",
                (PivotDriveNavigation.RunMode.PivotOnly, false) => "Goal을 원하는 회전 방향에 놓고 재생하세요.",
                _ => "씬에 배치한 Goal을 사용합니다. 방향 정렬이 필요하면 회전한 뒤 주행합니다."
            };
            EditorGUILayout.HelpBox(instructions, MessageType.Info);
        }
        serializedObject.ApplyModifiedProperties();
    }

    void DrawCheckpoint(string field, string label, string fileName, string folder)
    {
        var property = serializedObject.FindProperty(field);
        EditorGUILayout.LabelField(label, EditorStyles.boldLabel);
        using (new EditorGUILayout.HorizontalScope())
        {
            EditorGUILayout.PropertyField(property, GUIContent.none);
            if (!GUILayout.Button("파일 선택…", GUILayout.Width(82f))) return;
        }
        string projectRoot = Path.GetDirectoryName(Application.dataPath);
        string directory = Path.Combine(projectRoot, "UserSettings", folder);
        string selected = EditorUtility.OpenFilePanel($"{fileName} 선택", Directory.Exists(directory) ? directory : projectRoot, "bin");
        if (string.IsNullOrEmpty(selected)) return;
        string absolute = Path.GetFullPath(selected).Replace('\\', '/');
        string prefix = projectRoot.Replace('\\', '/') + "/";
        property.stringValue = absolute.StartsWith(prefix, StringComparison.OrdinalIgnoreCase)
            ? absolute.Substring(prefix.Length) : absolute;
    }
}
