using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public sealed class LocalExcavatorControls : EditorWindow
{
    ArticulationBody boom;
    ArticulationBody arm;
    ArticulationBody bucket;
    EmergencyStop emergencyStop;

    [MenuItem("OPERA/Excavator Controls")]
    public static void Open()
    {
        GetWindow<LocalExcavatorControls>("ZX120 Controls");
    }

    // Entry point for the local launcher after Unity finishes importing packages.
    public static void OpenSample()
    {
        var scene = EditorSceneManager.OpenScene("Assets/Scenes/SampleScene.unity");
        Open();
        Debug.Log("OPERA sample ready: " + scene.path + ", terrain: " +
                  (Object.FindObjectOfType<SoilParticleSettings>() != null) + ", ZX120: " +
                  (GameObject.Find("zx120") != null));
    }

    void OnInspectorUpdate()
    {
        Repaint();
    }

    void OnGUI()
    {
        if (!EditorApplication.isPlaying || Time.timeSinceLevelLoad < 0.5f)
        {
            EditorGUILayout.HelpBox("Open SampleScene and press Play. Controls appear after the ZX120 initializes.", MessageType.Info);
            return;
        }

        if (boom == null || arm == null || bucket == null)
        {
            var robot = GameObject.Find("zx120");
            if (robot != null)
            {
                foreach (var joint in robot.GetComponentsInChildren<ArticulationBody>())
                {
                    switch (joint.name)
                    {
                        case "boom_link": boom = joint; break;
                        case "arm_link": arm = joint; break;
                        case "bucket_link": bucket = joint; break;
                    }
                }
                if (boom != null) emergencyStop = EmergencyStop.GetEmergencyStop(boom.gameObject);
            }
            if (boom == null || arm == null || bucket == null)
            {
                EditorGUILayout.HelpBox("The active scene needs the ZX120 excavator.", MessageType.Warning);
                return;
            }
        }

        EditorGUILayout.LabelField("ZX120 joint targets (degrees)", EditorStyles.boldLabel);
        using (new EditorGUI.DisabledScope(emergencyStop != null && emergencyStop.isEmergencyStop))
        {
            JointSlider("Boom", boom);
            JointSlider("Arm", arm);
            JointSlider("Bucket", bucket);
        }

        var soil = SoilParticleSettings.instance;
        if (soil != null)
        {
            EditorGUILayout.Space();
            EditorGUI.BeginChangeCheck();
            float force = EditorGUILayout.FloatField("Stick Force", soil.stickForce);
            if (EditorGUI.EndChangeCheck() && !float.IsNaN(force) && !float.IsInfinity(force))
                soil.stickForce = Mathf.Max(0, force);
        }
    }

    static void JointSlider(string label, ArticulationBody joint)
    {
        var drive = joint.xDrive;
        EditorGUI.BeginChangeCheck();
        float target = EditorGUILayout.Slider(label, drive.target, drive.lowerLimit, drive.upperLimit);
        if (EditorGUI.EndChangeCheck())
        {
            drive.target = target;
            joint.xDrive = drive;
        }
    }
}
