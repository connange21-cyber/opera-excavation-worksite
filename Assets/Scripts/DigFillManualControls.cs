#if UNITY_EDITOR
using UnityEngine;

[DisallowMultipleComponent]
public sealed class DigFillManualControls : MonoBehaviour
{
    // Binding order matches PPO action IDs 1..8. Zero holds all four joint targets.
    static readonly (string joint, KeyCode minus, KeyCode plus, string minusLabel, string plusLabel)[] Bindings =
    {
        ("Boom", KeyCode.Q, KeyCode.W, "-  (Q)", "+  (W)"),
        ("Arm", KeyCode.A, KeyCode.S, "-  (A)", "+  (S)"),
        ("Bucket", KeyCode.Z, KeyCode.X, "-  (Z)", "+  (X)"),
        ("Swing", KeyCode.LeftArrow, KeyCode.RightArrow, "-  (Left)", "+  (Right)")
    };

    DigFillTrainingAgent agent;
    int mouseAction;
    bool hasFocus = true;
    Vector2 scroll;

    void Awake() => agent = GetComponent<DigFillTrainingAgent>();

    void Update()
    {
        if (Application.isBatchMode || !hasFocus || agent.Error != null) return;
        if (Input.GetKeyDown(KeyCode.R)) { Restart(); return; }
        if (!Input.GetMouseButton(0)) mouseAction = 0;
        if (agent.ManualTrialFinished) return;
        int action = mouseAction;
        for (int i = 0; i < Bindings.Length && action == 0; i++)
        {
            if (Input.GetKey(Bindings[i].minus)) action = 2 * i + 1;
            else if (Input.GetKey(Bindings[i].plus)) action = 2 * i + 2;
        }
        agent.SetManualAction(action);
    }

    void Restart()
    {
        mouseAction = 0;
        agent.RestartManualTrial();
    }

    void OnApplicationFocus(bool focused)
    {
        hasFocus = focused;
        if (!focused) Release();
    }

    void OnDisable() => Release();

    void Release()
    {
        mouseAction = 0;
        if (agent && !Application.isBatchMode) agent.SetManualAction(0);
    }

    void OnGUI()
    {
        if (Application.isBatchMode || !agent || agent.Error != null) return;
        // Keep the score panel at (12,12,390,150) visible in narrow Game views.
        float x = Screen.width >= 688 ? 414f : 12f;
        float y = x == 12f ? 174f : 12f;
        float width = Mathf.Min(262f, Screen.width - x - 12f);
        float height = Mathf.Min(194f, Screen.height - y - 6f);
        if (width <= 0f || height <= 0f) return;

        GUILayout.BeginArea(new Rect(x, y, width, height), GUI.skin.box);
        scroll = GUILayout.BeginScrollView(scroll);
        GUILayout.Label("Hold a key or button to move a joint");
        bool wasEnabled = GUI.enabled;
        GUI.enabled = wasEnabled && !agent.ManualTrialFinished;
        for (int i = 0; i < Bindings.Length; i++)
        {
            var binding = Bindings[i];
            GUILayout.BeginHorizontal();
            GUILayout.Label(binding.joint, GUILayout.Width(52));
            if (GUILayout.RepeatButton(binding.minusLabel)) mouseAction = 2 * i + 1;
            if (GUILayout.RepeatButton(binding.plusLabel)) mouseAction = 2 * i + 2;
            GUILayout.EndHorizontal();
        }
        GUI.enabled = wasEnabled;
        if (GUILayout.Button("Restart trial  (R)")) Restart();
        GUILayout.EndScrollView();
        GUILayout.EndArea();
    }
}
#endif
