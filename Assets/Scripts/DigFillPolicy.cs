using System;
using System.IO;

// A categorical policy with one tanh hidden layer. Parameters stay fixed during a rollout.
public sealed class DigFillPolicy
{
    public const int ActionCount = 9;
    const int Hidden = 24;
    const float LearningRate = 0.025f;
    const int CheckpointVersion = 1;
    readonly int inputs, hiddenBias, outputWeights, outputBias;
    readonly float[] weights, episodeScore, hidden = new float[Hidden], probabilities = new float[ActionCount];
    sealed class Rollout
    {
        public readonly float[] Score;
        public uint RandomState;
        public int Decisions;
        public Rollout(int size, uint state) { Score = new float[size]; RandomState = state; }
    }
    Rollout[] batch;
    uint randomState;
    int decisions;
    public int Episodes { get; private set; }
    public int Successes { get; private set; }

    public DigFillPolicy(int observationCount, int seed = 12345)
    {
        if (observationCount < 1 || observationCount > 4096) throw new ArgumentOutOfRangeException(nameof(observationCount));
        inputs = observationCount;
        hiddenBias = Hidden * inputs;
        outputWeights = hiddenBias + Hidden;
        outputBias = outputWeights + ActionCount * Hidden;
        weights = new float[outputBias + ActionCount];
        episodeScore = new float[weights.Length];
        randomState = seed == 0 ? 1u : unchecked((uint)seed);
        // Random hidden features with zero output weights give every action an equal chance before the first success.
        double scale = Math.Sqrt(6.0 / (inputs + Hidden));
        for (int i = 0; i < hiddenBias; i++) weights[i] = (float)((2 * NextUniform(ref randomState) - 1) * scale);
    }

    static double NextUniform(ref uint state)
    {
        // xorshift32 has a single serializable word of state for reproducible resumes.
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state / 4294967296.0;
    }

    void Forward(float[] observation)
    {
        if (observation == null || observation.Length != inputs) throw new ArgumentException("Unexpected observation length.");
        foreach (float value in observation)
            if (float.IsNaN(value) || float.IsInfinity(value)) throw new ArgumentException("Invalid observation value.");
        for (int h = 0; h < Hidden; h++)
        {
            double z = weights[hiddenBias + h];
            for (int i = 0; i < inputs; i++) z += (double)weights[h * inputs + i] * observation[i];
            hidden[h] = (float)Math.Tanh(z);
        }
        float maximum = float.NegativeInfinity;
        for (int a = 0; a < ActionCount; a++)
        {
            float logit = weights[outputBias + a];
            for (int h = 0; h < Hidden; h++) logit += weights[outputWeights + a * Hidden + h] * hidden[h];
            probabilities[a] = logit;
            maximum = Math.Max(maximum, logit);
        }
        float total = 0;
        for (int a = 0; a < ActionCount; a++)
        {
            probabilities[a] = (float)Math.Exp(probabilities[a] - maximum);
            total += probabilities[a];
        }
        for (int a = 0; a < ActionCount; a++) probabilities[a] /= total;
    }

    public float[] ActionProbabilities(float[] observation)
    {
        Forward(observation);
        return (float[])probabilities.Clone();
    }

    public int Sample(float[] observation)
    {
        if (batch != null) throw new InvalidOperationException("Specify the rollout slot during a batch.");
        int action = SampleInto(observation, episodeScore, ref randomState);
        decisions++;
        return action;
    }

    public void BeginBatch(int rolloutCount)
    {
        if (rolloutCount < 1) throw new ArgumentOutOfRangeException(nameof(rolloutCount));
        if (batch != null || decisions != 0) throw new InvalidOperationException("Finish the active rollout first.");
        batch = new Rollout[rolloutCount];
        for (int i = 0; i < rolloutCount; i++)
        {
            uint seed = randomState;
            if (rolloutCount > 1)
            {
                NextUniform(ref randomState);
                // Mix consecutive master states so neighboring workers don't get shifted copies
                // of the same action sequence. This permutation preserves distinct nonzero seeds.
                seed = randomState;
                seed ^= seed >> 16;
                seed = unchecked(seed * 0x85ebca6bu);
                seed ^= seed >> 13;
                seed = unchecked(seed * 0xc2b2ae35u);
                seed ^= seed >> 16;
            }
            batch[i] = new Rollout(weights.Length, seed);
        }
    }

    public int Sample(int slot, float[] observation)
    {
        if (batch == null) throw new InvalidOperationException("Start a rollout batch before sampling.");
        if (slot < 0 || slot >= batch.Length) throw new ArgumentOutOfRangeException(nameof(slot));
        Rollout rollout = batch[slot];
        int action = SampleInto(observation, rollout.Score, ref rollout.RandomState);
        rollout.Decisions++;
        return action;
    }

    public int SampleForPlayback(float[] observation) => SampleAction(observation, ref randomState);

    int SampleAction(float[] observation, ref uint state)
    {
        Forward(observation);
        double roll = NextUniform(ref state);
        int action = 0;
        while (action < ActionCount - 1 && roll >= probabilities[action])
        {
            roll -= probabilities[action];
            action++;
        }
        return action;
    }

    int SampleInto(float[] observation, float[] score, ref uint state)
    {
        int action = SampleAction(observation, ref state);
        // With gamma=1 and terminal-only reward, every step has the same return.
        // Sum grad(log policy(action | state)) now instead of keeping the entire trajectory.
        for (int a = 0; a < ActionCount; a++)
        {
            float error = (a == action ? 1f : 0f) - probabilities[a];
            score[outputBias + a] += error;
            for (int h = 0; h < Hidden; h++) score[outputWeights + a * Hidden + h] += error * hidden[h];
        }
        for (int h = 0; h < Hidden; h++)
        {
            float derivative = 0;
            for (int a = 0; a < ActionCount; a++)
                derivative += weights[outputWeights + a * Hidden + h] * ((a == action ? 1f : 0f) - probabilities[a]);
            derivative *= 1 - hidden[h] * hidden[h];
            score[hiddenBias + h] += derivative;
            for (int i = 0; i < inputs; i++) score[h * inputs + i] += derivative * observation[i];
        }
        return action;
    }

    public void FinishEpisode(float terminalReward)
    {
        if (batch != null) throw new InvalidOperationException("Finish a batched update with FinishBatch.");
        if (terminalReward != 0 && terminalReward != 1) throw new ArgumentOutOfRangeException(nameof(terminalReward));
        if (decisions == 0) throw new InvalidOperationException("No policy decisions in this episode.");
        if (terminalReward == 1)
        {
            ApplyGradient();
            Successes++;
        }
        Episodes++;
        DiscardEpisode();
    }

    public void FinishBatch(float[] terminalRewards)
    {
        if (batch == null) throw new InvalidOperationException("No active batch.");
        if (terminalRewards == null || terminalRewards.Length != batch.Length)
            throw new ArgumentException("One terminal reward per rollout is required.", nameof(terminalRewards));
        int successes = 0;
        for (int i = 0; i < batch.Length; i++)
        {
            if (batch[i].Decisions == 0) throw new InvalidOperationException("A rollout has no decisions.");
            if (terminalRewards[i] != 0 && terminalRewards[i] != 1) throw new ArgumentOutOfRangeException(nameof(terminalRewards));
            if (terminalRewards[i] == 1) successes++;
        }
        if (successes > 0)
        {
            for (int i = 0; i < batch.Length; i++)
            {
                if (terminalRewards[i] == 0) continue;
                float[] score = batch[i].Score;
                for (int j = 0; j < weights.Length; j++) episodeScore[j] += score[j];
            }
            for (int j = 0; j < weights.Length; j++) episodeScore[j] /= batch.Length;
            ApplyGradient();
        }
        Successes += successes;
        Episodes += batch.Length;
        DiscardEpisode();
    }

    void ApplyGradient()
    {
        // Clip after averaging so the step size doesn't grow with the number of areas.
        double squaredNorm = 0;
        foreach (float value in episodeScore) squaredNorm += (double)value * value;
        float step = (float)(LearningRate / Math.Max(1, Math.Sqrt(squaredNorm) / 10));
        for (int i = 0; i < weights.Length; i++) weights[i] += step * episodeScore[i];
    }

    public void DiscardEpisode()
    {
        if (batch != null && batch.Length == 1) randomState = batch[0].RandomState;
        batch = null;
        Array.Clear(episodeScore, 0, episodeScore.Length);
        decisions = 0;
    }

    public void Save(string path)
    {
        if (batch != null || decisions != 0) throw new InvalidOperationException("Save between completed rollout batches.");
        path = Path.GetFullPath(path);
        Directory.CreateDirectory(Path.GetDirectoryName(path));
        string temp = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            using (var stream = new FileStream(temp, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            using (var writer = new BinaryWriter(stream))
            {
                writer.Write(0x44464D43); // DFMC
                writer.Write(CheckpointVersion);
                writer.Write(inputs);
                writer.Write(Episodes);
                writer.Write(Successes);
                writer.Write(randomState);
                foreach (float value in weights) writer.Write(value);
                writer.Flush();
                stream.Flush(true);
            }
            if (File.Exists(path)) File.Replace(temp, path, null);
            else File.Move(temp, path);
        }
        finally { if (File.Exists(temp)) File.Delete(temp); }
    }

    public static DigFillPolicy Load(string path, int observationCount, int seed = 12345)
    {
        using (var reader = new BinaryReader(File.OpenRead(path)))
        {
            if (reader.ReadInt32() != 0x44464D43 || reader.ReadInt32() != CheckpointVersion || reader.ReadInt32() != observationCount)
                throw new InvalidDataException("Incompatible DigFill policy checkpoint.");
            var policy = new DigFillPolicy(observationCount, seed);
            policy.Episodes = reader.ReadInt32();
            policy.Successes = reader.ReadInt32();
            policy.randomState = reader.ReadUInt32();
            if (policy.Episodes < 0 || policy.Successes < 0 || policy.Successes > policy.Episodes || policy.randomState == 0)
                throw new InvalidDataException("Invalid DigFill checkpoint header.");
            for (int i = 0; i < policy.weights.Length; i++)
            {
                float value = reader.ReadSingle();
                if (float.IsNaN(value) || float.IsInfinity(value)) throw new InvalidDataException("Invalid policy weight.");
                policy.weights[i] = value;
            }
            if (reader.BaseStream.Position != reader.BaseStream.Length) throw new InvalidDataException("Unexpected checkpoint data.");
            return policy;
        }
    }
}
