using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using Process = System.Diagnostics.Process;
using ProcessStartInfo = System.Diagnostics.ProcessStartInfo;

public sealed class DigFillReplayArchive : ScriptableWizard
{
    const string Menu = "Tools/OperaSim/Replay archives/";
    const string Manifest = "manifest.json";
    const string BatchPlayback = "OperaSim.ReplayArchive.BatchPlayback";
    static string Project => Path.GetFullPath(Path.Combine(Application.dataPath, ".."));
    static string ProjectsFolder => Path.GetDirectoryName(Project);
    static string ArchiveRoot => Path.GetFullPath(Environment.GetEnvironmentVariable("OPERASIM_REPLAY_ARCHIVE_ROOT")
        ?? Path.Combine(ProjectsFolder, "OperaSim-Replays"));
    static string ArchivedExperiments => Path.Combine(ArchiveRoot, "snapshots");
    static bool archiveJobRunning;

    [Tooltip("A short name for this experiment, for example V3 box reward.")]
    public string experimentLabel;
    string selectedCheckpoint;

    [MenuItem(Menu + "Save current environment and policy...")]
    static void SelectPolicyToArchive()
    {
        string directory = Path.Combine(Project, "UserSettings", "DigOnlyRuns");
        string checkpoint = EditorUtility.OpenFilePanel("Choose the policy to archive with this environment",
            Directory.Exists(directory) ? directory : Project, "bin");
        if (string.IsNullOrEmpty(checkpoint)) return;
        var wizard = DisplayWizard<DigFillReplayArchive>("Save experiment replay", "Save snapshot");
        wizard.selectedCheckpoint = checkpoint;
        wizard.experimentLabel = Path.GetFileNameWithoutExtension(checkpoint);
        wizard.helpString = "This saves the current project files with the selected policy.\n" + checkpoint;
    }

    void OnWizardCreate()
    {
        if (archiveJobRunning || EditorApplication.isPlayingOrWillChangePlaymode) return;
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        for (int i = 0; i < SceneManager.sceneCount; i++)
            if (SceneManager.GetSceneAt(i).isDirty)
            {
                EditorUtility.DisplayDialog("Unsaved scene", "Save the edited scene before creating its snapshot.", "OK");
                return;
            }
        AssetDatabase.SaveAssets();
        RunArchiveTool("Save replay archive", "Save", "REPLAY_SNAPSHOT=",
            "-Checkpoint", selectedCheckpoint, "-Label", experimentLabel ?? "", "-ArchiveRoot", ArchiveRoot);
    }

    [MenuItem(Menu + "Restore archive as a separate Hub project...")]
    static void Restore()
    {
        string snapshot = EditorUtility.OpenFilePanel("Choose the archived manifest.json",
            Directory.Exists(ArchivedExperiments) ? ArchivedExperiments : ProjectsFolder, "json");
        if (string.IsNullOrEmpty(snapshot)) return;
        string parent = EditorUtility.OpenFolderPanel("Choose a parent folder for the restored Unity project", ProjectsFolder, "");
        if (string.IsNullOrEmpty(parent)) return;
        string stem = new DirectoryInfo(Path.GetDirectoryName(snapshot)).Name + "-replay";
        string destination = Path.Combine(parent, stem);
        for (int i = 2; Directory.Exists(destination) || File.Exists(destination); i++)
            destination = Path.Combine(parent, stem + "-" + i);
        RunArchiveTool("Restore replay archive", "Restore", "REPLAY_PROJECT=", "-Snapshot", snapshot, "-Destination", destination);
    }

    [Serializable]
    sealed class ReplayManifest { public string checkpoint = ""; }

    [MenuItem(Menu + "Play archived policy")]
    public static void PlayArchivedPolicy()
    {
        try
        {
            string manifest = Path.Combine(Project, "Replay", Manifest);
            string relative = JsonUtility.FromJson<ReplayManifest>(File.ReadAllText(manifest))?.checkpoint;
            if (string.IsNullOrWhiteSpace(relative) || Path.IsPathRooted(relative))
                throw new InvalidDataException("The replay manifest needs a project-relative checkpoint path.");
            string checkpoint = Path.GetFullPath(Path.Combine(Project, relative));
            if (!checkpoint.StartsWith(Project + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase) ||
                !File.Exists(checkpoint))
                throw new InvalidDataException("The archived checkpoint is missing from this project.");
            if (Application.isBatchMode) SessionState.SetBool(BatchPlayback, true);
            DigFillTrainingMenu.PlayCheckpoint(checkpoint);
        }
        catch (Exception error)
        {
            if (Application.isBatchMode)
            {
                SessionState.EraseBool(BatchPlayback);
                Debug.LogException(error);
                EditorApplication.Exit(1);
            }
            else EditorUtility.DisplayDialog("Cannot play archived policy", error.Message, "OK");
        }
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void WatchBatchPlayback()
    {
        if (!Application.isBatchMode || !SessionState.GetBool(BatchPlayback, false)) return;
        SessionState.EraseBool(BatchPlayback);
        var agent = UnityEngine.Object.FindAnyObjectByType<DigFillTrainingAgent>();
        double lastProgress = EditorApplication.timeSinceStartup;
        float lastElapsed = -1;
        EditorApplication.update += Watch;
        void Watch()
        {
            if (agent && agent.Error == null && EditorApplication.isPlaying)
            {
                if (agent.Elapsed != lastElapsed)
                {
                    lastElapsed = agent.Elapsed;
                    lastProgress = EditorApplication.timeSinceStartup;
                }
                if (agent.PlaybackFinished)
                {
                    EditorApplication.update -= Watch;
                    Debug.Log("REPLAY_ARCHIVE_PLAYBACK_COMPLETE");
                    EditorApplication.Exit(0);
                    return;
                }
                if (EditorApplication.timeSinceStartup - lastProgress < 180) return;
            }
            EditorApplication.update -= Watch;
            Debug.LogError(agent && agent.Error != null ? agent.Error : "Archived playback stopped without completing the episode.");
            EditorApplication.Exit(1);
        }
    }

    [MenuItem(Menu + "Save current environment and policy...", true)]
    [MenuItem(Menu + "Restore archive as a separate Hub project...", true)]
    static bool CanArchive() => !archiveJobRunning && !EditorApplication.isCompiling && !EditorApplication.isPlayingOrWillChangePlaymode;

    [MenuItem(Menu + "Play archived policy", true)]
    static bool CanPlay() => CanArchive() && File.Exists(Path.Combine(Project, "Replay", Manifest));

    // Each new PPO run owns one index. Only its first checkpoint reads the live project.
    [Serializable]
    internal sealed class PpoRunArchive
    {
        [Serializable]
        public sealed class SavedCheckpoint
        {
            public string checkpoint;
            public string manifest;
            public string error;
        }
        public string initialManifest;
        public List<SavedCheckpoint> checkpoints = new List<SavedCheckpoint>();
        internal int ArchivedCount => checkpoints.Count(item => !string.IsNullOrEmpty(item.manifest));

        internal void OnCheckpointSaved(string checkpoint)
        {
            string run = Directory.GetParent(Path.GetDirectoryName(checkpoint)).FullName;
            bool first = checkpoints.Count == 0;
            string label = Path.GetFileNameWithoutExtension(checkpoint) + " " + Path.GetFileName(run);
            var entry = new SavedCheckpoint { checkpoint = "checkpoints/" + Path.GetFileName(checkpoint) };
            checkpoints.Add(entry);
            Debug.Log($"REPLAY_ARCHIVE_BEGIN action={(first ? "Save" : "Attach")} checkpoint={checkpoint}");
            try
            {
                if (!first && string.IsNullOrEmpty(initialManifest))
                    throw new InvalidOperationException("The initial environment could not be archived. No pinned environment is available for this run.");
                if (!Application.isBatchMode)
                    EditorUtility.DisplayProgressBar("Archiving PPO checkpoint",
                        first ? "Saving this run's initial project and policy..." : "Saving the policy with this run's original project...", 0.5f);
                var command = first
                    ? ArchiveCommand("Save", "-Checkpoint", checkpoint, "-Label", label, "-ArchiveRoot", ArchiveRoot)
                    : ArchiveCommand("Attach", "-Checkpoint", checkpoint, "-Label", label, "-Snapshot", initialManifest);
                entry.manifest = Execute(command, "REPLAY_SNAPSHOT=");
                if (first) initialManifest = entry.manifest;
                Debug.Log("REPLAY_SNAPSHOT=" + entry.manifest);
            }
            catch (Exception error)
            {
                entry.error = error.Message;
                Debug.LogError($"REPLAY_ARCHIVE_FAILED checkpoint={checkpoint}\n{error.Message}\nTraining can continue with the checkpoint on disk.");
            }
            finally { if (!Application.isBatchMode) EditorUtility.ClearProgressBar(); }

            string index = Path.Combine(run, "replay-archive.json");
            string temp = index + "." + Guid.NewGuid().ToString("N") + ".tmp";
            try
            {
                File.WriteAllText(temp, JsonUtility.ToJson(this, true), new UTF8Encoding(false));
                if (File.Exists(index)) File.Replace(temp, index, null);
                else File.Move(temp, index);
            }
            catch (Exception error)
            {
                Debug.LogError($"Cannot update the replay index {index}. {error.Message}");
            }
            finally
            {
                try { if (File.Exists(temp)) File.Delete(temp); }
                catch (IOException error) { Debug.LogWarning(error.Message); }
                catch (UnauthorizedAccessException error) { Debug.LogWarning(error.Message); }
            }
        }
    }

    static ProcessStartInfo ArchiveCommand(string action, params string[] arguments)
    {
        string project = Project;
        string script = Path.Combine(project, "Replay-Environment.ps1");
        if (!File.Exists(script))
            throw new FileNotFoundException("The replay archive tool is missing.", script);
        var start = new ProcessStartInfo
        {
            FileName = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.System), "WindowsPowerShell", "v1.0", "powershell.exe"),
            WorkingDirectory = project,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8
        };
        // Pass paths and free-form labels as data, including spaces, quotes and non-ASCII text.
        start.EnvironmentVariables["OPERASIM_REPLAY_TOOL"] = script;
        var command = new StringBuilder("& $env:OPERASIM_REPLAY_TOOL -Action ").Append(action);
        for (int i = 0; i < arguments.Length; i += 2)
        {
            string key = "OPERASIM_REPLAY_ARG" + i;
            start.EnvironmentVariables[key] = arguments[i + 1];
            command.Append(' ').Append(arguments[i]).Append(" $env:").Append(key);
        }
        start.Arguments = "-NoProfile -NonInteractive -ExecutionPolicy RemoteSigned -Command \"" + command + "; if (!$?) { exit 1 }\"";
        return start;
    }

    static string Execute(ProcessStartInfo start, string marker)
    {
        using var process = Process.Start(start);
        var stdout = process.StandardOutput.ReadToEndAsync();
        var stderr = process.StandardError.ReadToEndAsync();
        process.WaitForExit();
        string output = stdout.GetAwaiter().GetResult();
        string error = stderr.GetAwaiter().GetResult();
        string lastMarker = output.Split('\n').LastOrDefault(s => s.StartsWith(marker, StringComparison.Ordinal));
        if (process.ExitCode != 0 || lastMarker == null)
            throw new IOException($"Archive tool exited with code {process.ExitCode}.\n{(error + "\n" + output).Trim()}");
        return lastMarker.Substring(marker.Length).Trim();
    }

    static void RunArchiveTool(string title, string action, string marker, params string[] arguments)
    {
        ProcessStartInfo start;
        try { start = ArchiveCommand(action, arguments); }
        catch (Exception error) { EditorUtility.DisplayDialog(title, error.Message, "OK"); return; }
        int progress = Progress.Start(title, "Working in the background", Progress.Options.Indefinite);
        archiveJobRunning = true;
        var job = Task.Run(() => Execute(start, marker));
        EditorApplication.update += FinishWhenReady;
        void FinishWhenReady()
        {
            if (!job.IsCompleted) return;
            EditorApplication.update -= FinishWhenReady;
            archiveJobRunning = false;
            Progress.Remove(progress);
            try
            {
                string path = job.GetAwaiter().GetResult();
                Debug.Log(title + "\n" + path);
                string next = action == "Restore"
                    ? "In Unity Hub use Add project from disk, select this folder, and open it. Then choose Tools > OperaSim > Replay archives > Play archived policy."
                    : "Keep this manifest and its archive store together. Restore it when you want a separate replay project.";
                if (EditorUtility.DisplayDialog(title, path + "\n\n" + next, "Show in Explorer", "Close"))
                    EditorUtility.RevealInFinder(path);
            }
            catch (Exception error)
            {
                Debug.LogError(title + "\n" + error.Message);
                EditorUtility.DisplayDialog(title, error.Message, "Close");
            }
        }
    }
}
