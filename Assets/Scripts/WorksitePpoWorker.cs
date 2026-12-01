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
    float[] observations = new float[ExcavationWorksite.ObservationCount];
    readonly float[] finalObservations = new float[DigOnlyPpoPolicy.FinalInputs];
    readonly List<DigOnlyPpoPolicy.Step> trajectory = new();
    readonly Dictionary<string, DigOnlyPpoPolicy> children = new();
    readonly Dictionary<string, (string path, bool fee)> childPaths = new();
    WorksiteStageEpisode episode;
    ExcavationWorksite previewSite;
    WorksiteJob job;
    DigOnlyPpoPolicy policy;
    DigOnlyPpoPolicy.Step lastChoice;
    string mailbox, combinedSkill;
    Process parent;
    float decisionIn, primitiveIn, totalReward;
    int selectedSkill, finalChoice;
    bool simulatedStep, creditLastTick, stopping, preview;
    bool removeCompletedJob;
    double nextPoll;
    WorksiteJob queuedPreview;
    HashSet<int> previewSeeds;
    public int PreviewRound { get; private set; }
    public int PreviewRounds { get; private set; }
    public int PreviewSeed { get; private set; }
    public bool PreviewComplete => preview && !stopping && !Running && PreviewRound == PreviewRounds && episode?.Done == true;
    public float? PreviewHeadingHoldSeconds => episode?.HeadingHoldSeconds;
    public WorksitePreviewStatistics PreviewStatistics { get; private set; }
    public event Action<ExcavationWorksite> PreviewRoundStarted;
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
        // Rebuild the worksite between rendered frames, outside the previous episode's physics tick.
        if (queuedPreview != null && !stopping)
        {
            var next = queuedPreview;
            queuedPreview = null;
            int seed;
            do { seed = Guid.NewGuid().GetHashCode() & int.MaxValue; }
            while (seed == 0 || !previewSeeds.Add(seed));
            next.seed = seed;
            PreviewRound++;
            try { StartEpisode(next); }
            catch (Exception error) { Fail(error); }
            return;
        }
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
            if (job == null && TryTakeJob(out string json))
                StartEpisode(JsonUtility.FromJson<WorksiteJob>(json));
        }
        catch (Exception error) { Fail(error); }
    }

    bool TryTakeJob(out string json)
    {
        json = null;
        string active = Path.Combine(mailbox, "active.json");
        try
        {
            if (removeCompletedJob)
            {
                File.Delete(active);
                removeCompletedJob = false;
            }
            string queued = Path.Combine(mailbox, "job.json");
            if (!File.Exists(queued)) return false;
            // The trainer publishes a complete file. Read it before claiming it so a
            // sharing violation leaves the assignment queued for the next idle poll.
            json = WorksiteRollout.ReadSharedText(queued);
            File.Move(queued, active);
            return true;
        }
        catch (IOException error) when (WorksiteRollout.IsSharingViolation(error))
        {
            return false;
        }
    }

    public void BeginPreview(WorksiteJob settings, int rounds = 1)
    {
        if (settings == null) throw new ArgumentNullException(nameof(settings));
        if (rounds < 1) throw new ArgumentOutOfRangeException(nameof(rounds));
        if (mailbox != null || Running || queuedPreview != null || stopping)
            throw new InvalidOperationException("Cannot start another policy on this worker.");
        // System.Random generates the same terrain for a seed and its negative.
        int layoutSeed = settings.seed == int.MinValue ? int.MaxValue : Math.Abs(settings.seed);
        previewSeeds = rounds > 1 ? new HashSet<int> { layoutSeed == 0 ? int.MaxValue : layoutSeed } : null;
        PreviewRounds = rounds;
        PreviewRound = 1;
        preview = true;
        PreviewStatistics = new WorksitePreviewStatistics(settings.fee, settings.stage != "combined");
        settings = JsonUtility.FromJson<WorksiteJob>(JsonUtility.ToJson(settings));
        if (settings.fee)
        {
            if (!settings.previewMaterial.custom) settings.previewMaterial = WorksiteFeeSoil.ManualMaterial.PreviewDefaults;
            settings.previewMaterial.ValidatePreview();
        }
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
        bool final = settings.stage == "final";
        if (final && (!preview || !settings.fee))
            throw new InvalidOperationException("5-1은 Unity FEE 시연에서 선택할 수 있습니다.");
        if (settings.fee && !preview && !WorksiteJob.SupportsFeeTraining(settings.stage, settings.phase))
            throw new InvalidOperationException("Unity FEE training supports 4A-5, 4A-6 and 4B-1.");
        string feePolicy = preview && settings.useCurrentFeeSettings && !final ? null :
            (combined ? settings.move : settings.policy);
        site.SetFeeEnabled(settings.fee, settings.materialEpisode, feePolicy);
        if (observations.Length != site.ActiveObservationCount)
            observations = new float[site.ActiveObservationCount];
        if (combined && !preview) throw new InvalidOperationException("Stage 5 is available in policy preview.");
        if (!preview || PreviewRound == 1)
            policy = combined ? null : DigOnlyPpoPolicy.LoadWorksite(settings.policy, settings.stage, settings.fee);
        policy?.SetSamplingSeed(settings.seed);
        if (settings.stage == "move" || combined)
        {
            LoadChild("drive", settings.drive, settings.fee);
            LoadChild("pivot", settings.pivot, settings.fee);
        }
        if (settings.stage == "dump" || combined) LoadChild("scoop", settings.scoop, settings.fee);
        if (combined)
        {
            LoadChild("move", settings.move, settings.fee);
            LoadChild("dump", settings.dump, settings.fee);
        }
        if (final)
        {
            var folder = WorksiteFeeSoil.PolicyRunFolder(new FileInfo(settings.policy).Directory).FullName;
            foreach (string child in new[] { "move", "dump", "drive", "pivot", "scoop" })
                LoadChild(child, Path.Combine(folder, "children", child, "policy.bin"), fee: true);
        }
        // Terrain randomness and action sampling are per episode, independent of worker assignment.
        UnityEngine.Random.InitState(settings.seed);
        episode = new WorksiteStageEpisode(site, settings.stage, settings.seed, settings.seconds, settings.phase,
                                           settings.pivotGoal, settings.simpleTurnTest, preview ? settings.previewMaterial : default);
        job = settings;
        trajectory.Clear();
        lastChoice = null;
        selectedSkill = finalChoice = -1;
        totalReward = decisionIn = primitiveIn = 0;
        simulatedStep = creditLastTick = false;
        Status = episode.CombinedScoopDelivery ? "4A-6 / A 굴착·적재" :
            combined ? "combined" : settings.stage + " / " + episode.PhaseName;
        if (combined) SelectSkill("move");
        // The next job is accepted in Update. Already scheduled FixedUpdates still run
        // after Finish pauses the world, so shrink the catch-up window as the worker accelerates.
        if (!preview)
            Time.maximumDeltaTime = Mathf.Clamp(.3333f / settings.timeScale, Time.fixedDeltaTime, .3333f);
        Time.timeScale = settings.timeScale;
        if (preview)
        {
            previewSite = site;
            site.PreviewWorker = this;
            PreviewStatistics.StartRound(site.ExcavatedAtALitres, site.NetFillAtBLitres);
            PreviewSeed = settings.seed;
            PreviewRoundStarted?.Invoke(site);
        }
    }

    void LoadChild(string stage, string path, bool fee)
    {
        if (string.IsNullOrEmpty(path)) throw new InvalidDataException($"Select a trained {stage} checkpoint.");
        if (childPaths.TryGetValue(stage, out var previous) && previous == (path, fee)) return;
        children[stage] = DigOnlyPpoPolicy.LoadWorksite(path, stage, fee);
        childPaths[stage] = (path, fee);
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
            bool settling = episode.Settling;
            bool delivering = episode.DeliveringScoopLoad;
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
            if (preview)
            {
                if (!delivering && episode.DeliveringScoopLoad)
                    Status = "4A-6 / B 운반·성토";
                if (settling)
                {
                    if (!episode.Settling) PreviewStatistics.StartRound(previewSite.ExcavatedAtALitres, previewSite.NetFillAtBLitres);
                }
                else
                {
                    // Worker runs before the worksite clears contact impulses for the next solve.
                    var soil = previewSite.Fee;
                    float? reaction = soil != null && soil.HasBladeSoilContact ? soil.BladeReaction.magnitude : (float?)null;
                    PreviewStatistics.Sample(dt, reaction, totalReward, previewSite.ExcavatedAtALitres, previewSite.NetFillAtBLitres);
                }
            }
            if (episode.Done) { Finish(); return; }
        }
        simulatedStep = true;
        creditLastTick = !episode.Settling && (!episode.NeedsScoop || job.stage == "final");
        if (episode.Settling)
        {
            episode.Apply(StraightDriveTraining.Brake, 0);
            return;
        }

        // Every expert holds its (track, joint) command for the same number of simulated seconds.
        if (primitiveIn > .0001f) return;
        primitiveIn = WorksiteJob.PrimitiveDecisionSeconds;
        if (job.stage == "final")
        {
            ApplyFinalChoice();
            return;
        }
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
            ApplyPrimitive(children["scoop"].BestAction(observations), "scoop");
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
                ApplyPrimitive(action, skill);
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
        if (job.fee && child == "pivot") episode.ObservePivotHeading(observations);
        ApplyPrimitive(children[child].BestAction(observations), child);
    }

    void ApplyFinalChoice()
    {
        bool newChoice = decisionIn <= .0001f || finalChoice < 0;
        if (newChoice)
        {
            episode.ObserveFinalManager(observations, finalObservations);
            finalChoice = policy.BestAction(finalObservations);
            decisionIn = ManagerPeriod;
        }
        bool move = finalChoice == 0;
        if (episode.SetFinalOption(move)) selectedSkill = -1;
        episode.ObserveFinalChild(observations);
        if (move && (newChoice || selectedSkill < 0))
        {
            int option = children["move"].BestAction(observations);
            if (option == 1 && selectedSkill != option)
            {
                episode.BeginFinalPivotOption();
                episode.ObserveFinalChild(observations);
            }
            selectedSkill = option;
        }
        string skill = move ? (selectedSkill == 0 ? "drive" : "pivot") :
            (episode.NeedsScoop ? "scoop" : "dump");
        if (skill == "pivot") episode.ObservePivotHeading(observations);
        Status = $"5-1 / {(move ? "move → " : "earthwork → ")}{skill}";
        ApplyPrimitive(children[skill].BestAction(observations), skill);
    }

    void ApplyPrimitive(int action, string skill)
    {
        if (job.fee && (action == 27 || action == 28))
        {
            episode.Apply(action == 27 ? BucketPivotArea.TrackLeft : BucketPivotArea.TrackRight,
                BucketPivotArea.Hold, pivotOption: skill == "pivot");
            return;
        }
        WorksiteJob.DecodePrimitive(action, out int track, out int joint);
        episode.Apply(track, joint, pivotOption: skill == "pivot");
    }

    void Finish()
    {
        episode.Apply(StraightDriveTraining.Brake, 0);
        Status = $"{job.stage} / {episode.PhaseName} / {episode.End} / reward {totalReward:F3} / phase score {episode.PhaseScore:P0}";
        if (preview)
        {
            PreviewStatistics.FinishRound();
            if (PreviewRounds > 1)
                Debug.Log($"Worksite preview {PreviewRound}/{PreviewRounds} · seed {PreviewSeed} · {Status}");
            if (PreviewRound < PreviewRounds) queuedPreview = job;
        }
        else
        {
            WorksiteRollout.Write(Path.Combine(mailbox, "result.bin"), job, trajectory,
                episode.Success, episode.End, episode.MetricsJson, totalReward);
            removeCompletedJob = true;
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

// One preview session. The current episode stays visible until the next round starts.
public sealed class WorksitePreviewStatistics
{
    readonly bool hasBladeSensor, hasReward;
    double cutBaselineL, fillBaselineL, roundImpulseNs;
    double completedContactSeconds, completedImpulseNs, completedReward, completedCutL, completedFillL;
    public int CompletedRounds { get; private set; }
    public double CurrentCutL { get; private set; }
    public double CurrentFillL { get; private set; }
    public double CurrentContactSeconds { get; private set; }
    public double CurrentReward { get; private set; }
    public double? CurrentMeanBladeN => CurrentContactSeconds > 0 ? roundImpulseNs / CurrentContactSeconds : null;
    public double? MeanBladeN => completedContactSeconds > 0 ? completedImpulseNs / completedContactSeconds : null;
    public double? MeanReward => hasReward && CompletedRounds > 0 ? completedReward / CompletedRounds : null;
    public double? MeanCutL => CompletedRounds > 0 ? completedCutL / CompletedRounds : null;
    public double? MeanFillL => CompletedRounds > 0 ? completedFillL / CompletedRounds : null;

    public WorksitePreviewStatistics(bool hasBladeSensor, bool hasReward)
    {
        this.hasBladeSensor = hasBladeSensor;
        this.hasReward = hasReward;
    }

    public void StartRound(double excavatedAtAL, double netFillAtBL)
    {
        cutBaselineL = excavatedAtAL;
        fillBaselineL = netFillAtBL;
        CurrentContactSeconds = roundImpulseNs = CurrentReward = CurrentCutL = CurrentFillL = 0;
    }

    public void Sample(float dt, float? contactReactionN, float rewardSoFar, double excavatedAtAL, double netFillAtBL)
    {
        if (hasBladeSensor && contactReactionN.HasValue)
        {
            CurrentContactSeconds += dt;
            roundImpulseNs += (double)contactReactionN.Value * dt;
        }
        CurrentReward = rewardSoFar;
        CurrentCutL = excavatedAtAL - cutBaselineL;
        CurrentFillL = netFillAtBL - fillBaselineL;
    }

    public void FinishRound()
    {
        CompletedRounds++;
        completedContactSeconds += CurrentContactSeconds;
        completedImpulseNs += roundImpulseNs;
        completedReward += CurrentReward;
        completedCutL += CurrentCutL;
        completedFillL += CurrentFillL;
    }

    public string CurrentText => Row("이번 판", CurrentMeanBladeN, hasReward ? CurrentReward : null, CurrentCutL, CurrentFillL);
    public string MeanText => Row($"완료 {CompletedRounds}판 평균", MeanBladeN, MeanReward, MeanCutL, MeanFillL);

    static string Row(string label, double? bladeN, double? reward, double? cutL, double? fillL)
        => $"{label}    {bladeN?.ToString("N0") ?? "—"} N   ·   {reward?.ToString("F3") ?? "—"} 점   ·   A {cutL?.ToString("F1") ?? "—"} L   ·   B {fillL?.ToString("F1") ?? "—"} L";
}
