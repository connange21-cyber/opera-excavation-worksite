using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using UnityEngine;
using Debug = UnityEngine.Debug;

// The environment owns PhysX on the Unity main thread. Each headless player hosts one world.
// Run before the worksite controller so it applies the new command in this same physics tick.
[DefaultExecutionOrder(-1100)]
public sealed class WorksitePpoWorker : MonoBehaviour
{
    const float ManagerPeriod = 1f;
    readonly float[] observations = new float[ExcavationWorksite.ObservationCount];
    readonly List<DigOnlyPpoPolicy.Step> trajectory = new();
    readonly Dictionary<string, DigOnlyPpoPolicy> children = new();
    readonly Dictionary<string, string> childPaths = new();
    WorksiteStageEpisode episode;
    WorksiteJob job;
    DigOnlyPpoPolicy policy;
    DigOnlyPpoPolicy.Step lastChoice;
    string mailbox, combinedSkill;
    Process parent;
    float decisionIn, primitiveIn, totalReward;
    int selectedSkill;
    bool simulatedStep, creditLastTick, stopping, preview;
    double nextPoll;
    public bool Running => job != null && !stopping;
    public string Status { get; private set; } = "";

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void BootWorker()
    {
        var args = Environment.GetCommandLineArgs();
        int index = Array.IndexOf(args, "-worksiteWorker");
        if (index < 0) return;
        var worker = new GameObject("Worksite PPO worker").AddComponent<WorksitePpoWorker>();
        try
        {
            worker.mailbox = Path.GetFullPath(args[index + 1]);
            Directory.CreateDirectory(worker.mailbox);
            int parentFlag = Array.IndexOf(args, "-worksiteParent");
            if (parentFlag >= 0)
                worker.parent = Process.GetProcessById(int.Parse(args[parentFlag + 1], CultureInfo.InvariantCulture));
            Application.runInBackground = true;
            QualitySettings.vSyncCount = 0;
            Application.targetFrameRate = -1;
            Time.timeScale = 0f;
        }
        catch (Exception error) { worker.Fail(error); }
    }

    void Update()
    {
        if (stopping || mailbox == null || Time.realtimeSinceStartupAsDouble < nextPoll) return;
        nextPoll = Time.realtimeSinceStartupAsDouble + (job == null ? .02 : .5);
        try
        {
            if (File.Exists(Path.Combine(mailbox, "stop")) || (parent != null && parent.HasExited))
            {
                stopping = true;
                Application.Quit(0);
                return;
            }
            if (job != null) return;
            string queued = Path.Combine(mailbox, "job.json");
            if (!File.Exists(queued)) return;
            string active = Path.Combine(mailbox, "active.json");
            // A Windows file lock can outlive the rename. Retry each file operation separately.
            WorksiteRollout.RetrySharing(() => File.Move(queued, active));
            string contents = null;
            WorksiteRollout.RetrySharing(() => contents = File.ReadAllText(active));
            StartEpisode(JsonUtility.FromJson<WorksiteJob>(contents));
        }
        catch (Exception error) { Fail(error); }
    }

    public void BeginPreview(WorksiteJob settings)
    {
        if (mailbox != null || Running) throw new InvalidOperationException("A policy is already running.");
        preview = true;
        settings.evaluate = true;
        StartEpisode(settings);
    }

    void StartEpisode(WorksiteJob settings)
    {
        if (settings == null || !float.IsFinite(settings.seconds) || settings.seconds <= 0 ||
            !float.IsFinite(settings.timeScale) || settings.timeScale <= 0)
            throw new InvalidDataException("Duration and simulation speed must be positive and finite.");
        var site = FindFirstObjectByType<ExcavationWorksite>();
        if (!site || !site.Map) throw new InvalidOperationException("ExcavationWorksite must be initialized.");
        bool combined = settings.stage == "combined";
        if (combined && !preview) throw new InvalidOperationException("Stage 5 is available in policy preview.");
        policy = combined ? null : DigOnlyPpoPolicy.LoadWorksite(settings.policy, settings.stage);
        policy?.SetSamplingSeed(settings.seed);
        if (settings.stage == "move" || combined)
        {
            LoadChild("drive", settings.drive);
            LoadChild("pivot", settings.pivot);
        }
        if (settings.stage == "dump" || combined) LoadChild("scoop", settings.scoop);
        if (combined)
        {
            LoadChild("move", settings.move);
            LoadChild("dump", settings.dump);
        }
        // Terrain randomness and action sampling are per episode, independent of worker assignment.
        UnityEngine.Random.InitState(settings.seed);
        episode = new WorksiteStageEpisode(site, settings.stage, settings.seed, settings.seconds, settings.phase);
        job = settings;
        trajectory.Clear();
        lastChoice = null;
        selectedSkill = -1;
        totalReward = decisionIn = primitiveIn = 0;
        simulatedStep = creditLastTick = false;
        Status = combined ? "combined" : settings.stage + " / " + episode.PhaseName;
        if (combined) SelectSkill("move");
        // The next job is accepted in Update. Already scheduled FixedUpdates still run
        // after Finish pauses the world, so shrink the catch-up window as the worker accelerates.
        if (!preview)
            Time.maximumDeltaTime = Mathf.Clamp(.3333f / settings.timeScale, Time.fixedDeltaTime, .3333f);
        Time.timeScale = settings.timeScale;
    }

    void LoadChild(string stage, string path)
    {
        if (string.IsNullOrEmpty(path)) throw new InvalidDataException($"Select a trained {stage} checkpoint.");
        if (childPaths.TryGetValue(stage, out string previous) && previous == path) return;
        children[stage] = DigOnlyPpoPolicy.LoadWorksite(path, stage);
        childPaths[stage] = path;
    }

    public void SelectSkill(string skill)
    {
        if (job?.stage != "combined" || (skill != "move" && skill != "scoop" && skill != "dump"))
            throw new InvalidOperationException("Manual skill selection requires the combined stage.");
        // Apply the requested switch at the next 0.2 s actuator decision.
        combinedSkill = skill;
        Status = "combined / " + skill;
    }

    void FixedUpdate()
    {
        if (!Running) return;
        try { Advance(Time.fixedDeltaTime); }
        catch (Exception error) { Fail(error); }
    }

    void Advance(float dt)
    {
        if (simulatedStep)
        {
            // Only record reward *after* the preceding command has actually affected PhysX.
            decisionIn -= dt;
            primitiveIn -= dt;
            float reward = episode.Tick(dt, primitiveIn <= .0001f);
            if (creditLastTick)
            {
                totalReward += reward;
                if (lastChoice != null)
                {
                    lastChoice.Reward += reward;
                    lastChoice.DurationSeconds += dt;
                }
            }
            if (episode.Done) { Finish(); return; }
        }
        simulatedStep = true;
        creditLastTick = !episode.Settling && !episode.NeedsScoop;
        if (episode.Settling)
        {
            episode.Apply(StraightDriveTraining.Brake, 0);
            return;
        }

        // Every expert holds its (track, joint) command for the same number of simulated seconds.
        if (primitiveIn > .0001f) return;
        primitiveIn = WorksiteJob.PrimitiveDecisionSeconds;
        bool combined = job.stage == "combined";
        string skill = combined ? combinedSkill : job.stage;
        if (combined && skill != episode.CombinedSkill)
        {
            episode.SetCombinedSkill(skill);
            decisionIn = 0;
            selectedSkill = -1;
        }
        episode.Observe(observations);
        if (episode.NeedsScoop)
        {
            // The frozen scoop executes the same actuator commands as in its own stage.
            ApplyPrimitive(children["scoop"].BestAction(observations));
            return;
        }
        bool manager = skill == "move";
        if (!manager || decisionIn <= .0001f)
        {
            int action;
            if (combined) action = children[skill].BestAction(observations);
            else if (job.evaluate) action = policy.BestAction(observations);
            else
            {
                lastChoice = policy.Decide(observations);
                lastChoice.DurationSeconds = 0;
                trajectory.Add(lastChoice);
                action = lastChoice.Action;
            }
            if (!manager)
            {
                ApplyPrimitive(action);
                return;
            }
            if (action == 1 && selectedSkill != action)
            {
                episode.BeginPivotOption();
                episode.Observe(observations);
            }
            selectedSkill = action;
            decisionIn = ManagerPeriod;
        }
        string child = selectedSkill == 0 ? "drive" : "pivot";
        ApplyPrimitive(children[child].BestAction(observations));
    }

    void ApplyPrimitive(int action)
    {
        WorksiteJob.DecodePrimitive(action, out int track, out int joint);
        episode.Apply(track, joint);
    }

    void Finish()
    {
        episode.Apply(StraightDriveTraining.Brake, 0);
        Status = $"{job.stage} / {episode.PhaseName} / {episode.End} / reward {totalReward:F3} / phase score {episode.PhaseScore:P0}";
        if (!preview)
        {
            WorksiteRollout.RetrySharing(() => File.Delete(Path.Combine(mailbox, "active.json")));
            WorksiteRollout.Write(Path.Combine(mailbox, "result.bin"), job, trajectory,
                episode.Success, episode.End, episode.MetricsJson, totalReward);
            Time.timeScale = 0f;
            nextPoll = 0;
        }
        job = null;
    }

    void Fail(Exception error)
    {
        stopping = true;
        Status = error.Message;
        Debug.LogException(error);
        if (mailbox == null) return;
        try { File.WriteAllText(Path.Combine(mailbox, "error.txt"), error.ToString()); }
        finally { Application.Quit(1); }
    }

    void OnDestroy() => parent?.Dispose();
}
