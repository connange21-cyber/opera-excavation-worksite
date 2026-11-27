using System;
using System.Collections;
using System.Reflection;
using UnityEditor;
using UnityEngine;

// Batch entry point: exercise the same manual menu, scene and controls as an operator.
public static class DigFillManualChecks
{
    const string Pending = "OperaSim.DigFill.ManualChecks";
    const BindingFlags PrivateInstance = BindingFlags.NonPublic | BindingFlags.Instance;

    public static void Run()
    {
        if (!Application.isBatchMode) throw new InvalidOperationException("Run this check in batch mode.");
        SessionState.SetBool(Pending, true);
        DigFillManualMenu.Run();
        if (!EditorApplication.isPlayingOrWillChangePlaymode)
            throw new InvalidOperationException("The manual menu did not start Play Mode.");
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void Attach()
    {
        if (!SessionState.GetBool(Pending, false)) return;
        SessionState.EraseBool(Pending);
        var agent = UnityEngine.Object.FindFirstObjectByType<DigFillTrainingAgent>();
        if (!agent)
        {
            Debug.LogError("Manual check did not find the dig and fill scene agent.");
            EditorApplication.Exit(1);
            return;
        }
        agent.StartCoroutine(RunChecked(agent));
    }

    static IEnumerator RunChecked(DigFillTrainingAgent agent)
    {
        double deadline = EditorApplication.timeSinceStartup + 60;
        var steps = CheckTrial(agent);
        int exitCode = 0;
        while (true)
        {
            try
            {
                Require(agent.Error == null, agent.Error);
                Require(EditorApplication.timeSinceStartup < deadline, "Manual check timed out.");
                if (!steps.MoveNext()) break;
            }
            catch (Exception error)
            {
                Debug.LogException(error);
                exitCode = 1;
                break;
            }
            yield return steps.Current;
        }
        if (exitCode == 0) Debug.Log("DIG_FILL_MANUAL_CHECK_PASS");
        EditorApplication.Exit(exitCode);
    }

    static IEnumerator CheckTrial(DigFillTrainingAgent agent)
    {
        var tick = new WaitForFixedUpdate();
        yield return tick; // Wait for the menu's runtime initializer and the agent's Start.
        Require(agent.GetComponent<DigFillManualControls>(), "Manual controls were not attached.");
        agent.episodeSeconds = 5;
        Time.timeScale = 8;
        while (agent.Elapsed < 0.2f) yield return tick;

        var map = agent.GetComponent<DigFillTrainingMap>();
        var initial = Array.ConvertAll(map.Joints, joint => joint.xDrive.target);
        agent.SetManualAction(7); // Swing -.
        float start = agent.Elapsed;
        while (agent.Elapsed < start + 0.5f) yield return tick;
        float swing = map.Joints[3].xDrive.target;
        Require(swing < initial[3] - 1, "Swing - did not decrease the swing target.");
        for (int i = 0; i < 3; i++)
            Require(Mathf.Approximately(initial[i], map.Joints[i].xDrive.target), "Swing moved another drive.");
        agent.SetManualAction(0);

        // Apply one known volume change to the temporary play-mode terrain to exercise the HUD score.
        double baseline = map.Soil.TerrainFillVolume - (double)Field(agent, "boxFill");
        var change = typeof(SoilParticleSettings).GetMethod("TryChangeTrainingHeight", PrivateInstance);
        var args = new object[] { map.FillZone.center, 0.005f, false };
        Require((bool)change.Invoke(map.Soil, args), "The B box must be on the terrain for this score check.");
        while (!agent.ManualTrialFinished) yield return tick;
        Require(Mathf.Approximately(swing, map.Joints[3].xDrive.target), "Releasing the controls did not hold the target.");
        double fill = (double)Field(agent, "boxFill");
        Require(fill > 0 && Math.Abs(fill - (map.Soil.TerrainFillVolume - baseline)) < 0.00001, "B net fill score mismatch.");
        Require(agent.SaveDirectory == null && Field(agent, "policy") == null && Field(agent, "digPolicy") == null
            && Field(agent, "trajectory") == null, "Manual control initialized training or policy state.");
        Debug.Log($"DIG_FILL_MANUAL_CHECK swing={swing:F1} B={fill * 1000:F2}L elapsed={agent.Elapsed:F2}");

        agent.RestartManualTrial();
        yield return tick;
        Require(!agent.ManualTrialFinished && agent.Elapsed < 0.1f, "Restart did not reset the timer.");
        Require((double)Field(agent, "boxFill") == 0 && (double)Field(agent, "boxCut") == 0, "Restart retained a box score.");
        for (int i = 0; i < initial.Length; i++)
            Require(Mathf.Approximately(initial[i], map.Joints[i].xDrive.target), "Restart did not restore the pose.");
    }

    static object Field(DigFillTrainingAgent agent, string name) =>
        typeof(DigFillTrainingAgent).GetField(name, PrivateInstance).GetValue(agent);

    static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }
}
