using System;
using System.IO;

public static class DigFillPolicyChecks
{
#if UNITY_EDITOR
#endif
    public static void Run()
    {
        var policy = new DigFillPolicy(3, 42);
        var input = new[] { 0.3f, -0.7f, 1f };
        float[] initial = policy.ActionProbabilities(input);
        float sum = 0;
        foreach (float probability in initial)
        {
            Require(Math.Abs(probability - 1f / DigFillPolicy.ActionCount) < 0.000001, "Initial actions have unequal probabilities.");
            sum += probability;
        }
        Require(Math.Abs(sum - 1) < 0.00001, "Invalid categorical distribution.");

        int action = policy.Sample(input);
        RequireEqual(initial, policy.ActionProbabilities(input));
        policy.FinishEpisode(1);
        float[] learned = policy.ActionProbabilities(input);
        Require(learned[action] > initial[action], "Successful action did not become more probable.");
        policy.Sample(input);
        policy.FinishEpisode(0);
        RequireEqual(learned, policy.ActionProbabilities(input));
        policy.Sample(input);
        policy.DiscardEpisode();
        Require(policy.Episodes == 2 && policy.Successes == 1, "Discarding a rollout changed counters.");

        string path = Path.Combine(Path.GetTempPath(), "digfill-check-" + Guid.NewGuid().ToString("N"));
        try
        {
            policy.Save(path);
            policy.Save(path); // Replace an existing checkpoint atomically as happens during training.
            var restored = DigFillPolicy.Load(path, 3);
            RequireEqual(learned, restored.ActionProbabilities(input));
            Require(restored.Episodes == policy.Episodes && restored.Successes == policy.Successes, "Counters failed to restore.");
            for (int i = 0; i < 32; i++) Require(policy.Sample(input) == restored.Sample(input), "RNG failed to resume.");
            policy.FinishEpisode(1);
            restored.FinishEpisode(1);
            RequireEqual(policy.ActionProbabilities(input), restored.ActionProbabilities(input));
        }
        finally { if (File.Exists(path)) File.Delete(path); }
        CheckBatchGradient();
        CheckBatchResume();
#if UNITY_EDITOR
        UnityEngine.Debug.Log("PASS DigFill single and parallel REINFORCE updates, rollout isolation and checkpoint resume.");
#endif
    }

    static void CheckBatchGradient()
    {
        var policy = new DigFillPolicy(3, 42);
        var zero = new float[3]; // Initially only the output bias receives a gradient here.
        var distractor = new[] { 0.2f, -0.5f, 1f };
        float[] initial = policy.ActionProbabilities(zero);
        policy.BeginBatch(2);
        int action = policy.Sample(0, zero);
        bool incompleteRejected = false;
        try { policy.FinishBatch(new[] { 1f, 0f }); }
        catch (InvalidOperationException) { incompleteRejected = true; }
        Require(incompleteRejected && policy.Episodes == 0, "An incomplete batch was committed.");
        for (int i = 0; i < 40; i++) policy.Sample(1, distractor);
        RequireEqual(initial, policy.ActionProbabilities(zero));
        policy.FinishBatch(new[] { 1f, 0f });
        // One successful decision gives the chosen logit an advantage of learningRate / 2:
        // both rollouts count toward the average, and the failed trajectory contributes zero.
        double odds = Math.Exp(0.025 / 2);
        float[] learned = policy.ActionProbabilities(zero);
        for (int i = 0; i < learned.Length; i++)
        {
            double expected = (i == action ? odds : 1) / (odds + learned.Length - 1);
            Require(Math.Abs(learned[i] - expected) < 1e-6, "Incorrect batch gradient or leaked failed trajectory.");
        }
        policy.BeginBatch(2);
        policy.Sample(1, distractor);
        policy.Sample(0, zero);
        policy.DiscardEpisode();
        RequireEqual(learned, policy.ActionProbabilities(zero));
        Require(policy.Episodes == 2 && policy.Successes == 1, "Incorrect counters after batch/discard.");
    }

    static void CheckBatchResume()
    {
        var original = new DigFillPolicy(3, 73);
        var replay = new DigFillPolicy(3, 73);
        var input = new[] { 0.3f, -0.7f, 1f };
        string path = Path.Combine(Path.GetTempPath(), "digfill-batch-check-" + Guid.NewGuid().ToString("N"));
        try
        {
            // Reverse the worker order on replay. Each worker should draw its own reproducible actions.
            for (int batch = 0; batch < 2; batch++)
            {
                original.BeginBatch(2);
                replay.BeginBatch(2);
                bool sawDifferentActions = false;
                for (int step = 0; step < 32; step++)
                {
                    int first = original.Sample(0, input);
                    int second = original.Sample(1, input);
                    Require(replay.Sample(1, input) == second && replay.Sample(0, input) == first,
                        "Worker scheduling or checkpoint resume changed the actions.");
                    if (first != second) sawDifferentActions = true;
                }
                Require(sawDifferentActions, "Worker random streams are identical.");
                float[] rewards = { 1f, batch };
                original.FinishBatch(rewards);
                replay.FinishBatch(rewards);
                RequireEqual(original.ActionProbabilities(input), replay.ActionProbabilities(input));
                Require(original.Episodes == replay.Episodes && original.Successes == replay.Successes, "Batch counters differ.");
                if (batch == 0)
                {
                    replay.Save(path);
                    replay = DigFillPolicy.Load(path, 3);
                }
            }
            // A final partial batch of one must be exactly equivalent to the legacy single-area path.
            replay.BeginBatch(1);
            for (int i = 0; i < 24; i++)
                Require(original.Sample(input) == replay.Sample(0, input), "Single-area stream changed.");
            original.FinishEpisode(1);
            replay.FinishBatch(new[] { 1f });
            RequireEqual(original.ActionProbabilities(input), replay.ActionProbabilities(input));
            Require(replay.Episodes == 5 && replay.Successes == 4, "Last partial batch was counted incorrectly.");
        }
        finally { if (File.Exists(path)) File.Delete(path); }
    }

    static void RequireEqual(float[] expected, float[] actual)
    {
        for (int i = 0; i < expected.Length; i++) Require(expected[i] == actual[i], "Action distribution changed unexpectedly.");
    }

    static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }
}
