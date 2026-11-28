using System;
using System.Collections.Generic;
using System.IO;

// The experiment build adds "partial" to its private copy of DigOnlyPpoPolicy.
// This keeps the v3 actor and critic, .bin layout and action sampler identical to Unity playback.
public sealed partial class DigOnlyPpoPolicy
{
    const float A3CEntropyWeight = .01f;
    const float A3CValueWeight = .5f;
    const float A3CGradientNormLimit = 5f;

    public int A3CWeightCount => weights.Length;
    public int A3CUpdateCount => steps;

    public float[] A3CCopyWeights() => (float[])weights.Clone();

    public void A3CSetWeights(float[] values)
    {
        CheckA3CVector(values, weights.Length, "policy weights");
        Array.Copy(values, weights, weights.Length);
    }

    public float A3CValue(float[] observation)
    {
        CheckA3CVector(observation, inputs, "observation");
        float value = Forward(observation);
        if (!float.IsFinite(value)) throw new InvalidDataException("Non-finite critic output.");
        return value;
    }

    // A PPO warm start imports the same policy but starts a fresh A3C optimizer.
    // Normal A3C-to-A3C resume uses LoadWorksite without this reset.
    public void A3CResetOptimizer()
    {
        Array.Clear(first, 0, first.Length);
        Array.Clear(second, 0, second.Length);
        steps = 0;
    }

    public void A3CSetEpisodes(int completed)
    {
        if (completed < Episodes) throw new ArgumentOutOfRangeException(nameof(completed));
        Episodes = completed;
    }

    // Compute on the same frozen worker weights that sampled these actions.
    // bootstrap is the next state's value for a chunk boundary, or zero at episode end.
    public float[] A3CGradient(IReadOnlyList<Step> chunk, float bootstrap)
    {
        if (chunk == null || chunk.Count == 0) throw new ArgumentException("Empty A3C chunk.", nameof(chunk));
        if (!float.IsFinite(bootstrap)) throw new InvalidDataException("Invalid bootstrap value.");

        var result = new float[weights.Length];
        var actorDelta = new float[actionCount];
        float discountedReturn = bootstrap;
        for (int i = chunk.Count - 1; i >= 0; i--)
        {
            Step step = chunk[i];
            if (step == null || (uint)step.Action >= actionCount || !float.IsFinite(step.Reward))
                throw new InvalidDataException("Invalid A3C decision.");
            float value = A3CValue(step.Observation);
            discountedReturn = step.Reward + Gamma * discountedReturn;
            // Treat the bootstrapped return and the actor's advantage as constants.
            float advantage = discountedReturn - value;
            float criticDelta = A3CValueWeight * advantage;

            double entropy = 0;
            for (int a = 0; a < actionCount; a++)
            {
                float p = probabilities[a];
                if (p > 0) entropy -= p * Math.Log(p);
            }
            for (int a = 0; a < actionCount; a++)
            {
                float p = probabilities[a];
                float entropyDelta = p > 0 ? (float)(-p * (Math.Log(p) + entropy)) : 0f;
                actorDelta[a] = advantage * ((a == step.Action ? 1f : 0f) - p) + A3CEntropyWeight * entropyDelta;
                result[Output(a) + Hidden] += actorDelta[a];
            }

            int valueRow = Output(outputCount - 1);
            result[valueRow + Hidden] += criticDelta;
            for (int h = 0; h < Hidden; h++)
            {
                float hiddenDelta = weights[valueRow + h] * criticDelta;
                result[valueRow + h] += hidden[h] * criticDelta;
                for (int a = 0; a < actionCount; a++)
                {
                    int index = Output(a) + h;
                    result[index] += hidden[h] * actorDelta[a];
                    hiddenDelta += weights[index] * actorDelta[a];
                }
                hiddenDelta *= 1f - hidden[h] * hidden[h];
                int row = h * stride;
                result[row + inputs] += hiddenDelta;
                for (int j = 0; j < inputs; j++)
                    result[row + j] += hiddenDelta * step.Observation[j];
            }
        }
        for (int i = 0; i < result.Length; i++) result[i] /= chunk.Count;
        CheckA3CVector(result, weights.Length, "local gradient");
        return result;
    }

    // Only the supervisor calls this, serially as worker gradients arrive.
    // Adam's two moments and step counter already have slots in the existing .bin format.
    public void A3CApply(float[] meanGradient, float learningRate)
    {
        CheckA3CVector(meanGradient, weights.Length, "received gradient");
        if (!float.IsFinite(learningRate) || learningRate <= 0f)
            throw new ArgumentOutOfRangeException(nameof(learningRate));
        double squaredNorm = 0;
        foreach (float g in meanGradient) squaredNorm += (double)g * g;
        double norm = Math.Sqrt(squaredNorm);
        double scale = norm > A3CGradientNormLimit ? A3CGradientNormLimit / norm : 1.0;
        int next = checked(steps + 1);
        double correction1 = 1.0 - Math.Pow(.9, next);
        double correction2 = 1.0 - Math.Pow(.999, next);
        for (int i = 0; i < weights.Length; i++)
        {
            float g = (float)(meanGradient[i] * scale);
            first[i] = .9f * first[i] + .1f * g;
            second[i] = .999f * second[i] + .001f * g * g;
            double delta = learningRate * (first[i] / correction1) / (Math.Sqrt(second[i] / correction2) + 1e-8);
            weights[i] += (float)delta;
            if (!float.IsFinite(weights[i])) throw new ArithmeticException("Non-finite A3C policy update.");
        }
        steps = next;
    }

    static void CheckA3CVector(float[] values, int expected, string name)
    {
        if (values == null || values.Length != expected) throw new InvalidDataException($"Wrong length for {name}.");
        foreach (float value in values)
            if (!float.IsFinite(value)) throw new InvalidDataException($"Non-finite value in {name}.");
    }
}
