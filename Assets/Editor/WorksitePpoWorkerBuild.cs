using System;
using System.Diagnostics;
using System.IO;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEngine;
using Debug = UnityEngine.Debug;

public static class WorksitePpoWorkerBuild
{
    public const string ScenePath = "Assets/Scenes/ExcavationWorksite.unity";
    static Process building;

    // Build from the private project prepared by the launcher. This leaves the open Editor
    // and the original project's sensor package intact while the standalone player compiles.
    [MenuItem("Tools/OperaSim/Worksite PPO/Build worker player")]
    static void BuildFromEditor()
    {
        if (building != null && !building.HasExited) return;
        string root = Directory.GetParent(Application.dataPath).FullName;
        string script = Path.Combine(root, "Train-WorksitePPO.ps1");
        if (!File.Exists(script)) throw new FileNotFoundException("Worksite build launcher is missing.", script);
        building = Process.Start(new ProcessStartInfo
        {
            FileName = "powershell.exe",
            Arguments = "-NoProfile -ExecutionPolicy RemoteSigned -File \"" + script + "\" -BuildOnly",
            WorkingDirectory = root, UseShellExecute = false, CreateNoWindow = true,
            WindowStyle = ProcessWindowStyle.Hidden
        });
        Debug.Log("Worksite worker build started. Training commands use this same build.");
        EditorApplication.update += CheckBuild;
    }

    static void CheckBuild()
    {
        if (building == null || !building.HasExited) return;
        EditorApplication.update -= CheckBuild;
        int code = building.ExitCode;
        building.Dispose();
        building = null;
        if (code == 0) Debug.Log("Built Worksite PPO player.");
        else Debug.LogError($"Worksite player build exited with code {code}. Check the build log under Logs.");
    }

    // Command line: -executeMethod WorksitePpoWorkerBuild.Build -worksitePlayer <absolute exe>.
    public static void Build()
    {
        var args = Environment.GetCommandLineArgs();
        int index = Array.IndexOf(args, "-worksitePlayer");
        if (!Application.isBatchMode || index < 0 || index + 1 >= args.Length)
            throw new ArgumentException("Build the player with Train-WorksitePPO.ps1 -BuildOnly.");
        string path = Path.GetFullPath(args[index + 1]);
        Directory.CreateDirectory(Path.GetDirectoryName(path));
        var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
        {
            scenes = new[] { ScenePath }, locationPathName = path,
            target = BuildTarget.StandaloneWindows64, options = BuildOptions.None
        });
        if (report.summary.result != BuildResult.Succeeded)
            throw new InvalidOperationException($"Worksite player build {report.summary.result}, errors {report.summary.totalErrors}.");
        Debug.Log("Built worksite player " + path);
    }
}
