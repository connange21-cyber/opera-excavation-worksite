using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Threading;
using UnityEngine;

// Added only to the private A3C build. The small hooks in the ordinary worker
// retain its original physical tick, observation and reward ordering.
public sealed partial class WorksitePpoWorker
{
    int a3cRolloutSteps, a3cChunkIndex, a3cVersion;
    bool A3CTraining => a3cRolloutSteps != 0 && job != null && !job.evaluate;

    void ConfigureA3C(string[] args)
    {
        int flag = Array.IndexOf(args, "-worksiteA3CSteps");
        if (flag < 0) return;
        if (flag + 1 >= args.Length || !int.TryParse(args[flag + 1], NumberStyles.None,
            CultureInfo.InvariantCulture, out a3cRolloutSteps) || a3cRolloutSteps < 1)
            throw new ArgumentException("-worksiteA3CSteps requires a positive action count.");
    }

    void BeginA3CEpisode(WorksiteJob settings)
    {
        if (a3cRolloutSteps != 0 && settings.stage != "pivot")
            throw new ArgumentException("The A3C test worker supports the pivot stage.");
        a3cChunkIndex = 0;
        a3cVersion = settings.version;
    }

    void StopA3CWorker()
    {
        stopping = true;
        Application.Quit(0);
    }

    void SendCompletedA3CRollout()
    {
        // Advance has credited all physical time for the previous decision.
        // Use its successor observation to bootstrap before drawing the next action.
        if (A3CTraining && trajectory.Count == a3cRolloutSteps)
            SendA3CChunk(false, policy.A3CValue(observations));
    }

    void SendA3CChunk(bool terminal, float bootstrap)
    {
        var chunk = new WorksiteA3CIpc.Chunk {
            episode = job.episode, seed = job.seed, phase = job.phase,
            index = ++a3cChunkIndex, version = a3cVersion, steps = trajectory.Count,
            terminal = terminal, success = terminal && episode.Success,
            end = terminal ? episode.End : "", metricsJson = terminal ? episode.MetricsJson : "",
            totalReward = totalReward,
            gradient = trajectory.Count == 0 ? Array.Empty<float>() : policy.A3CGradient(trajectory, bootstrap)
        };
        WorksiteA3CIpc.WriteChunk(mailbox, chunk, policy.A3CWeightCount);

        // This is a separate headless process. Waiting inside its FixedUpdate keeps PhysX,
        // the observed state, and the credited action at the same decision boundary.
        var wait = Stopwatch.StartNew();
        while (true)
        {
            if (WorksiteA3CIpc.TryTakeAck(mailbox, chunk, policy.A3CWeightCount, out var ack))
            {
                policy.A3CSetWeights(ack.weights);
                a3cVersion = ack.version;
                break;
            }
            if (File.Exists(Path.Combine(mailbox, "stop")) || (parent != null && parent.HasExited))
                throw new OperationCanceledException("A3C supervisor stopped.");
            if (wait.Elapsed.TotalSeconds > 600)
                throw new TimeoutException($"A3C acknowledgement timed out for episode {job.episode}, chunk {chunk.index}.");
            Thread.Sleep(5);
        }
        trajectory.Clear();
        lastChoice = null;
    }
}
