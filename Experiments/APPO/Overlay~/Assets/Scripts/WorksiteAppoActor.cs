using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Threading;

public sealed partial class WorksitePpoWorker
{
    const int AppoQueueCapacity = 4;
    int appoSteps, appoIndex, appoVersion;
    string appoWeightsPath;
    bool AppoTraining => appoSteps > 0 && job != null && !job.evaluate;

    void ConfigureAppo(string[] args)
    {
        int flag = Array.IndexOf(args, "-worksiteAppoSteps");
        if (flag < 0) return;
        int snapshot = Array.IndexOf(args, "-worksiteAppoWeights");
        if (flag + 1 >= args.Length || !int.TryParse(args[flag + 1], NumberStyles.None,
            CultureInfo.InvariantCulture, out appoSteps) || appoSteps < 1 || snapshot < 0 || snapshot + 1 >= args.Length)
            throw new ArgumentException("APPO workers need a positive segment length and a shared weights path.");
        appoWeightsPath = Path.GetFullPath(args[snapshot + 1]);
    }

    void BeginAppoEpisode(WorksiteJob settings)
    {
        if (appoSteps > 0 && (settings.stage != "pivot" || settings.phase < 1 || settings.phase > 2))
            throw new ArgumentException("This APPO experiment supports pivot phases 2-1 and 2-2.");
        appoIndex = 0;
        appoVersion = settings.version;
    }

    void SendReadyAppoSegment()
    {
        // At this decision boundary the preceding action's last physics tick was credited,
        // and observations already contains its successor. Never change policy mid-segment.
        if (!AppoTraining || trajectory.Count != appoSteps) return;
        SendAppoSegment(false);
        if (WorksiteAppoIpc.TryGetNewWeights(appoWeightsPath, appoVersion, policy.AppoWeightCount,
            out int version, out float[] weights))
        {
            policy.AppoSetWeights(weights);
            appoVersion = version;
        }
    }

    void SendAppoSegment(bool terminal)
    {
        int index = ++appoIndex;
        if (index > AppoQueueCapacity)
        {
            // Backpressure only when this particular actor has four outstanding segments.
            // No global barrier, and no waiting for an optimizer step after every segment.
            string oldest = WorksiteAppoIpc.ChunkPath(mailbox, job.episode, index - AppoQueueCapacity);
            var wait = Stopwatch.StartNew();
            while (File.Exists(oldest))
            {
                if (File.Exists(Path.Combine(mailbox, "stop")) || (parent != null && parent.HasExited))
                    throw new OperationCanceledException("APPO trainer stopped.");
                if (wait.Elapsed.TotalSeconds > 600)
                    throw new TimeoutException("APPO trainer did not consume its queued rollout.");
                Thread.Sleep(5);
            }
        }
        var chunk = new WorksiteAppoIpc.Chunk {
            episode = job.episode, phase = job.phase, seed = job.seed, index = index, version = appoVersion,
            terminal = terminal, success = terminal && episode.Success, totalReward = totalReward,
            end = terminal ? episode.End : "", metricsJson = terminal ? episode.MetricsJson : "",
            rollout = new DigOnlyPpoPolicy.AppoRollout {
                Steps = trajectory, BootstrapObservation = terminal ? null : observations
            }
        };
        WorksiteAppoIpc.WriteChunk(mailbox, chunk);
        trajectory.Clear();
        lastChoice = null;
    }
}
