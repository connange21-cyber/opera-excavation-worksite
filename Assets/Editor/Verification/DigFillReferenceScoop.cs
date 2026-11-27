using UnityEditor;
using UnityEngine;

// A repeatable mechanism check, kept in the Editor assembly and out of all policy updates.
public static class DigFillReferenceScoop
{
    const string Pending = "OperaSim.DigFill.ReferenceScoop";

    public static void Run()
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode) return;
        SessionState.SetBool(Pending, true);
        DigFillTrainingMenu.Run();
        if (!EditorApplication.isPlayingOrWillChangePlaymode) SessionState.EraseBool(Pending);
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void Attach()
    {
        if (!SessionState.GetBool(Pending, false)) return;
        SessionState.EraseBool(Pending);
        var agent = Object.FindFirstObjectByType<DigFillTrainingAgent>();
        if (!agent) return;
        var map = agent.GetComponent<DigFillTrainingMap>();
        agent.decisionSeconds = 0.1f;
        agent.episodeSeconds = 50f;
        // Boom, arm, bucket, swing and dwell seconds. Each command still moves one joint.
        float[,] poses = {
            {-28,114, 46,  0,1.2f}, {-28,114,122,  0,1f}, {-46,114,122,  0,1.6f},
            {-46,114,122,-60,1.6f}, {-46,140,122,-60,1f}, {-46,140,-20,-60,2f},
            {-46,140,-20,  0,5f}
        };
        float dwell = 0;
        int phase = 0;
        agent.DiagnosticAction = _ =>
        {
            if (phase == poses.GetLength(0)) return 0;
            for (int i = 0; i < 4; i++)
            {
                float offset = poses[phase, i] - map.Joints[i].xDrive.target;
                if (Mathf.Abs(offset) > (i == 3 ? 1.1f : 1.72f))
                    return 1 + 2 * i + (offset > 0 ? 1 : 0);
            }
            dwell += agent.decisionSeconds;
            if (dwell + 0.01f >= poses[phase, 4]) { phase++; dwell = 0; }
            return 0;
        };
        agent.DiagnosticFinished += (success, volume) =>
        {
            string message = $"One-bucket physics check: delivered {volume*1000:F1} L / {agent.GoalVolume*1000:F1} L, dug {map.Soil.TrainingDugCount} particles.";
            if (success) Debug.Log("PASS " + message);
            else Debug.LogWarning("Goal missed. " + message);
            agent.enabled = false;
            EditorApplication.delayCall += () => EditorApplication.isPlaying = false;
        };
    }
}
