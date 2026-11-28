using System;
using System.Collections.Generic;
using System.IO;

// Included only in the private APPO build. The ordinary v3 checkpoint stores the
// shared actor/critic, Adam moments and optimizer step used by both learners.
public sealed partial class DigOnlyPpoPolicy
{
    public sealed class AppoRollout
    {
        public List<Step> Steps = new List<Step>();
        // Observation immediately after the last action. Null means a true episode end.
        public float[] BootstrapObservation;
    }

    public readonly struct AppoStats
    {
        public readonly int Decisions;
        public readonly float MeanImportance, ClipFraction;

        public AppoStats(int decisions, float meanImportance, float clipFraction)
        {
            Decisions = decisions;
            MeanImportance = meanImportance;
            ClipFraction = clipFraction;
        }
    }

    struct AppoTarget
    {
        public Step Step;
        public float ReferenceLogProbability, Importance, Advantage, ValueTarget;
    }

    public int AppoWeightCount => weights.Length;
    // Adam epochs, including those in the source checkpoint. Trainer versions count batches.
    public int AppoUpdateCount => steps;
    public float[] AppoCopyWeights() => (float[])weights.Clone();

    public void AppoSetWeights(float[] snapshot)
    {
        CheckAppoVector(snapshot, weights.Length, "policy weights");
        Array.Copy(snapshot, weights, weights.Length);
    }

    public void AppoSetEpisodes(int completed)
    {
        if (completed < Episodes) throw new ArgumentOutOfRangeException(nameof(completed));
        Episodes = completed;
    }

    // pi_ref is frozen at the start of this batch. mu is the policy that actually
    // sampled each action. Truncated importance ratios (rho=c<=1) correct V-trace
    // targets for worker lag; PPO clips changes from pi_ref across optimizer epochs.
    public AppoStats AppoTrain(IReadOnlyList<AppoRollout> rollouts, float learningRate, float clip, int epochs)
    {
        if (rollouts == null) throw new ArgumentNullException(nameof(rollouts));
        if (!float.IsFinite(learningRate) || learningRate <= 0f) throw new ArgumentOutOfRangeException(nameof(learningRate));
        if (!float.IsFinite(clip) || clip <= 0f || clip >= 1f) throw new ArgumentOutOfRangeException(nameof(clip));
        if (epochs < 1) throw new ArgumentOutOfRangeException(nameof(epochs));

        int count = 0;
        foreach (AppoRollout rollout in rollouts)
        {
            if (rollout?.Steps == null) throw new InvalidDataException("APPO rollout is missing decisions.");
            count = checked(count + rollout.Steps.Count);
        }
        if (count == 0) throw new InvalidDataException("APPO batch contains no decisions.");

        var targets = new AppoTarget[count];
        int offset = 0;
        double sum = 0, squares = 0, totalImportance = 0;
        bool manager = checkpointMagic == WorksiteMagic + WorksiteJob.MoveIndex;
        foreach (AppoRollout rollout in rollouts)
        {
            float nextValue = rollout.BootstrapObservation == null ? 0f : AppoValue(rollout.BootstrapObservation);
            float nextTrace = nextValue;
            for (int i = rollout.Steps.Count - 1; i >= 0; i--)
            {
                Step step = rollout.Steps[i];
                if (step == null || (uint)step.Action >= actionCount || !float.IsFinite(step.Reward) ||
                    !float.IsFinite(step.LogProbability) || step.LogProbability > 0f ||
                    !float.IsFinite(step.DurationSeconds) || step.DurationSeconds <= 0f)
                    throw new InvalidDataException("Invalid action, reward, or behavior log probability in APPO rollout.");
                float value = AppoValue(step.Observation);
                float logRef = LogProbability(step.Action);
                float importance = (float)Math.Exp(Math.Min(0f, logRef - step.LogProbability));
                // Match the PPO manager's semi-Markov discount for variable-duration options.
                float discount = manager ? (float)Math.Pow(Gamma, step.DurationSeconds) : Gamma;
                float lambda = manager ? (float)Math.Pow(Lambda, step.DurationSeconds) : Lambda;
                float tdError = step.Reward + discount * nextValue - value;
                float trace = value + importance * (tdError + discount * lambda * (nextTrace - nextValue));
                float advantage = step.Reward + discount * nextTrace - value;
                if (!float.IsFinite(advantage) || !float.IsFinite(trace)) throw new ArithmeticException("Non-finite APPO target.");
                targets[offset + i] = new AppoTarget {
                    Step = step, ReferenceLogProbability = logRef, Importance = importance,
                    Advantage = advantage, ValueTarget = trace
                };
                sum += advantage;
                squares += (double)advantage * advantage;
                totalImportance += importance;
                nextTrace = trace;
                nextValue = value;
            }
            offset += rollout.Steps.Count;
        }

        double mean = sum / count;
        double deviation = Math.Sqrt(Math.Max(0, squares / count - mean * mean) + 1e-8);
        for (int i = 0; i < count; i++)
            targets[i].Advantage = (float)((targets[i].Advantage - mean) / deviation) * targets[i].Importance;

        long outsideClip = 0;
        for (int epoch = 0; epoch < epochs; epoch++)
        {
            Array.Clear(gradient, 0, gradient.Length);
            foreach (AppoTarget target in targets)
                if (AccumulateAppo(target, clip)) outsideClip++;
            ApplyAppoGradient(count, learningRate);
        }
        return new AppoStats(count, (float)(totalImportance / count), (float)(outsideClip / ((double)count * epochs)));
    }

    float AppoValue(float[] observation)
    {
        CheckAppoVector(observation, inputs, "observation");
        float value = Forward(observation);
        if (!float.IsFinite(value)) throw new ArithmeticException("Non-finite APPO critic value.");
        return value;
    }

    static void CheckAppoVector(float[] vector, int length, string name)
    {
        if (vector == null || vector.Length != length) throw new InvalidDataException($"Invalid APPO {name} length.");
        foreach (float element in vector)
            if (!float.IsFinite(element)) throw new InvalidDataException($"Non-finite APPO {name}.");
    }

    bool AccumulateAppo(AppoTarget target, float clip)
    {
        Step step = target.Step;
        float value = Forward(step.Observation);
        float ratio = (float)Math.Exp(LogProbability(step.Action) - target.ReferenceLogProbability);
        bool above = ratio > 1f + clip, below = ratio < 1f - clip;
        bool saturated = target.Advantage >= 0f ? above : below;
        float actor = saturated ? 0f : ratio * target.Advantage;
        float critic = .5f * (target.ValueTarget - value);
        int valueRow = Output(outputCount - 1);
        gradient[valueRow + Hidden] += critic;
        for (int a = 0; a < actionCount; a++)
            gradient[Output(a) + Hidden] += actor * ((a == step.Action ? 1f : 0f) - probabilities[a]);
        for (int h = 0; h < Hidden; h++)
        {
            float back = critic * weights[valueRow + h];
            gradient[valueRow + h] += critic * hidden[h];
            for (int a = 0; a < actionCount; a++)
            {
                int index = Output(a) + h;
                float delta = actor * ((a == step.Action ? 1f : 0f) - probabilities[a]);
                gradient[index] += delta * hidden[h];
                back += delta * weights[index];
            }
            back *= 1f - hidden[h] * hidden[h];
            int row = h * stride;
            gradient[row + inputs] += back;
            for (int j = 0; j < inputs; j++) gradient[row + j] += back * step.Observation[j];
        }
        return above || below;
    }

    void ApplyAppoGradient(int count, float learningRate)
    {
        int next = checked(steps + 1);
        double correction = Math.Sqrt(1 - Math.Pow(.999, next)) / (1 - Math.Pow(.9, next));
        for (int i = 0; i < weights.Length; i++)
        {
            float g = gradient[i] / count;
            first[i] = .9f * first[i] + .1f * g;
            second[i] = .999f * second[i] + .001f * g * g;
            weights[i] += (float)(learningRate * correction * first[i] / (Math.Sqrt(second[i]) + 1e-8));
            if (!float.IsFinite(weights[i])) throw new ArithmeticException("Non-finite APPO policy update.");
        }
        steps = next;
    }
}
