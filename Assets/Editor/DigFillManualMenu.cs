using UnityEditor;
using UnityEngine;

public static class DigFillManualMenu
{
    const string Pending = "OperaSim.DigFill.ManualTrial";

    static bool CanRun() => !EditorApplication.isPlayingOrWillChangePlaymode;

    public static void Run()
    {
        if (!CanRun()) return;
        SessionState.SetBool(Pending, true);
        try { DigFillTrainingMenu.RunInScene(DigFillTrainingMenu.ActiveTrainingScene ?? DigFillTrainingMenu.ScenePath); }
        finally
        {
            if (!EditorApplication.isPlayingOrWillChangePlaymode) SessionState.EraseBool(Pending);
        }
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void BeginManualTrial()
    {
        if (!SessionState.GetBool(Pending, false)) return;
        SessionState.EraseBool(Pending);
        var agent = Object.FindFirstObjectByType<DigFillTrainingAgent>();
        if (!agent)
        {
            Debug.LogError("The cut and fill scene needs a DigFillTrainingAgent for manual control.");
            EditorApplication.isPlaying = false;
            return;
        }
        Time.timeScale = 1f;
        agent.ConfigureManualTrial(30f);
        agent.gameObject.AddComponent<DigFillManualControls>();
    }
}
