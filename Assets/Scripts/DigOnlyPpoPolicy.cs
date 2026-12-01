using System;
using System.Collections.Generic;
using System.IO;

// Full-batch PPO for the small vector policy. Each worker supplies one timed trajectory.
public sealed class DigOnlyPpoPolicy
{
    const int Hidden = 24, Epochs = 4;
    const int LegacyOutputs = DigFillPolicy.ActionCount + 1;
    const float Gamma = .99f, Lambda = .95f;
    const int Magic = 0x31505044;
    const int BucketPivotMagic = 0x31564950; // PIV1, including the pivot action-space size
    const int GroundNavigationMagic = 0x3156414E; // NAV1
    const int PivotDriveManagerMagic = 0x3152474D; // MGR1 (38 inputs, drive/pivot)
    const int WorksiteMagic = 0x33535740; // v3 has a distinct signature even for the two-option manager.
    readonly int inputs, stride, outputStart, outputCount, actionCount, checkpointMagic;
    readonly float learningRate, clipEpsilon;
    readonly float[] weights, gradient, first, second;
    readonly float[] hidden = new float[Hidden], probabilities;
    uint rng;
    int steps;
    public int Episodes { get; private set; }
    public int CompletedBatches => steps / Epochs;

    public sealed class Step
    {
        public float[] Observation;
        public int Action;
        public float LogProbability, Value, Reward, Advantage, Return;
        public float DurationSeconds = 1f;
    }

    public DigOnlyPpoPolicy(int inputs, int seed, int actionCount = DigFillPolicy.ActionCount)
        : this(inputs, seed, actionCount, Magic) { }

    public static DigOnlyPpoPolicy CreateBucketPivot(int observationCount, int seed, int actionCount) =>
        new DigOnlyPpoPolicy(observationCount, seed, actionCount, BucketPivotMagic);

    public static DigOnlyPpoPolicy CreateGroundNavigation(int observationCount, int seed, int actionCount) =>
        new DigOnlyPpoPolicy(observationCount, seed, actionCount, GroundNavigationMagic);

    public static DigOnlyPpoPolicy CreatePivotDriveManager(int observationCount, int seed, int actionCount) =>
        new DigOnlyPpoPolicy(observationCount, seed, actionCount, PivotDriveManagerMagic);

    public static DigOnlyPpoPolicy CreateWorksite(string stage, int seed, bool fee = false)
    {
        int index = WorksiteJob.StageIndex(stage);
        return fee
            ? new DigOnlyPpoPolicy(WorksiteFeeSoil.Inputs, seed, index == WorksiteJob.MoveIndex ? 2 : WorksiteFeeSoil.PrimitiveActions,
                                   WorksiteFeeSoil.Magic + index)
            : new DigOnlyPpoPolicy(WorksiteJob.Inputs, seed, WorksiteJob.Actions(stage), WorksiteMagic + index);
    }

    public static DigOnlyPpoPolicy LoadWorksite(string path, string stage, bool fee = false)
    {
        if (fee && stage == "final") return Load(path, FinalInputs, 2, FinalMagic);
        int index = WorksiteJob.StageIndex(stage);
        return fee
            ? Load(path, WorksiteFeeSoil.Inputs, index == WorksiteJob.MoveIndex ? 2 : WorksiteFeeSoil.PrimitiveActions,
                   WorksiteFeeSoil.Magic + index)
            : Load(path, WorksiteJob.Inputs, WorksiteJob.Actions(stage), WorksiteMagic + index);
    }

    // Identical snapshot weights, independent exploration for each episode in the worker pool.
    public void SetSamplingSeed(int seed) => rng = seed == 0 ? 1u : unchecked((uint)seed);

    public const int FinalInputs = WorksiteFeeSoil.Inputs + 4;
    const int FinalMagic = WorksiteFeeSoil.Magic + 5;
    bool IsFee => checkpointMagic == FinalMagic ||
        (checkpointMagic >= WorksiteFeeSoil.Magic && checkpointMagic < WorksiteFeeSoil.Magic + WorksiteJob.Stages.Length);
    bool IsWorksite => IsFee || (checkpointMagic >= WorksiteMagic && checkpointMagic < WorksiteMagic + WorksiteJob.Stages.Length);

    DigOnlyPpoPolicy(int inputs, int seed, int actionCount, int checkpointMagic)
    {
        this.checkpointMagic = checkpointMagic;
        // Match the Isaac FEE learning rate and probability-ratio clip during Unity fine-tuning.
        learningRate = IsFee ? .0001f : .003f;
        clipEpsilon = IsFee ? .2f : .5f;
        outputCount = IsWorksite || checkpointMagic == GroundNavigationMagic || checkpointMagic == PivotDriveManagerMagic
            ? actionCount + 1 : LegacyOutputs;
        if (actionCount < 2 || actionCount >= outputCount) throw new ArgumentOutOfRangeException(nameof(actionCount));
        this.inputs = inputs;
        this.actionCount = actionCount;
        probabilities = new float[actionCount];
        stride = inputs + 1;
        outputStart = Hidden * stride;
        weights = new float[outputStart + outputCount * (Hidden + 1)];
        gradient = new float[weights.Length];
        first = new float[weights.Length];
        second = new float[weights.Length];
        rng = seed == 0 ? 1u : unchecked((uint)seed);
        float scale = (float)Math.Sqrt(6.0 / (inputs + Hidden));
        for (int h = 0; h < Hidden; h++)
            for (int i = 0; i < inputs; i++) weights[h * stride + i] = (float)(2 * Uniform() - 1) * scale;
    }

    double Uniform()
    {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng / 4294967296.0;
    }

    int Output(int row) => outputStart + row * (Hidden + 1);

    float Forward(float[] observation)
    {
        for (int h = 0; h < Hidden; h++)
        {
            int row = h * stride;
            float sum = weights[row + inputs];
            for (int i = 0; i < inputs; i++) sum += weights[row + i] * observation[i];
            hidden[h] = (float)Math.Tanh(sum);
        }
        // Actor 출력에 softmax를 적용한다. 상위 정책에서는 probabilities[0]이 주행, [1]이 회전 확률이다.
        // 최대 로짓을 먼저 빼면 확률은 같고 exp의 오버플로를 방지할 수 있다.
        float maximum = float.NegativeInfinity;
        for (int a = 0; a < actionCount; a++) maximum = Math.Max(maximum, probabilities[a] = OutputValue(a));
        float total = 0;
        for (int a = 0; a < actionCount; a++) total += probabilities[a] = (float)Math.Exp(probabilities[a] - maximum);
        for (int a = 0; a < actionCount; a++) probabilities[a] /= total;
        return OutputValue(outputCount - 1); // Critic의 상태가치. 행동 확률에는 포함하지 않는다.
    }

    float OutputValue(int a)
    {
        int row = Output(a);
        float result = weights[row + Hidden];
        for (int h = 0; h < Hidden; h++) result += weights[row + h] * hidden[h];
        return result;
    }

    public Step Decide(float[] observation)
    {
        float value = Forward(observation);
        int action = SampleAction();
        return new Step { Observation = (float[])observation.Clone(), Action = action, Value = value,
                          LogProbability = LogProbability(action) };
    }

    public int SampleForPlayback(float[] observation)
    {
        Forward(observation);
        return SampleAction();
    }

    public int BestAction(float[] observation)
    {
        Forward(observation);
        int action = 0;
        for (int a = 1; a < actionCount; a++)
            if (probabilities[a] > probabilities[action]) action = a;
        return action;
    }

    int SampleAction()
    {
        double roll = Uniform();
        int action = 0;
        while (action < actionCount - 1 && roll >= probabilities[action]) roll -= probabilities[action++];
        return action;
    }

    float LogProbability(int action) => (float)Math.Log(Math.Max(1e-8f, probabilities[action]));

    public void Train(IReadOnlyList<List<Step>> trajectories, int episodeCount)
    {
        int count = 0;
        double sum = 0, squares = 0;
        for (int e = 0; e < episodeCount; e++)
        {
            var trajectory = trajectories[e];
            float nextValue = 0, advantage = 0;
            for (int i = trajectory.Count - 1; i >= 0; i--)
            {
                Step step = trajectory[i];
                if (checkpointMagic == PivotDriveManagerMagic)
                {
                    // 상위의 한 선택은 길이가 다르다. 끝에서 받은 정차 보상과 다음 상태 가치를
                    // 실제로 경과한 시뮬레이션 초만큼 할인해, 앞서 회전을 고른 선택에도 전달한다.
                    float discount = (float)Math.Pow(Gamma, step.DurationSeconds);
                    float trace = (float)Math.Pow(Lambda, step.DurationSeconds);
                    advantage = discount * (step.Reward + nextValue + trace * advantage) - step.Value;
                }
                else if (checkpointMagic == WorksiteMagic + WorksiteJob.MoveIndex)
                {
                    // Manager actions can span different time intervals. The worker emits the
                    // sum earned during this decision; bootstrap and trace use elapsed seconds.
                    float discount = (float)Math.Pow(Gamma, step.DurationSeconds);
                    float trace = (float)Math.Pow(Lambda, step.DurationSeconds);
                    advantage = step.Reward - step.Value + discount * (nextValue + trace * advantage);
                }
                else
                {
                    advantage = step.Reward + Gamma * nextValue - step.Value + Gamma * Lambda * advantage;
                }
                step.Advantage = advantage;
                step.Return = advantage + step.Value;
                nextValue = step.Value;
                sum += advantage;
                squares += (double)advantage * advantage;
                count++;
            }
        }
        if (count == 0)
        {
            // Every 4B attempt in this batch timed out under the frozen scoop policy.
            // They count as failed tasks but produced no dump actions to differentiate.
            if (!IsWorksite) throw new InvalidOperationException("PPO needs at least one decision.");
            Episodes += episodeCount;
            return;
        }
        float mean = (float)(sum / count);
        float deviation = (float)Math.Sqrt(Math.Max(0, squares / count - sum / count * (sum / count)) + 1e-8);
        for (int epoch = 0; epoch < Epochs; epoch++)
        {
            Array.Clear(gradient, 0, gradient.Length);
            for (int e = 0; e < episodeCount; e++)
                foreach (Step step in trajectories[e]) Accumulate(step, (step.Advantage - mean) / deviation);
            Update(count);
        }
        Episodes += episodeCount;
    }

    void Accumulate(Step step, float advantage)
    {
        float value = Forward(step.Observation);
        float ratio = (float)Math.Exp(Math.Max(-20, Math.Min(20, LogProbability(step.Action) - step.LogProbability)));
        bool clipped = advantage >= 0 ? ratio > 1 + clipEpsilon : ratio < 1 - clipEpsilon;
        float actor = clipped ? 0 : ratio * advantage;
        float critic = .5f * (step.Return - value);
        int valueRow = Output(outputCount - 1);
        gradient[valueRow + Hidden] += critic;
        for (int a = 0; a < actionCount; a++)
            gradient[Output(a) + Hidden] += actor * ((a == step.Action ? 1 : 0) - probabilities[a]);
        for (int h = 0; h < Hidden; h++)
        {
            float back = critic * weights[valueRow + h];
            gradient[valueRow + h] += critic * hidden[h];
            for (int a = 0; a < actionCount; a++)
            {
                int index = Output(a) + h;
                float delta = actor * ((a == step.Action ? 1 : 0) - probabilities[a]);
                gradient[index] += delta * hidden[h];
                back += delta * weights[index];
            }
            back *= 1 - hidden[h] * hidden[h];
            int row = h * stride;
            gradient[row + inputs] += back;
            for (int i = 0; i < inputs; i++) gradient[row + i] += back * step.Observation[i];
        }
    }

    void Update(int count)
    {
        steps++;
        float rate = (float)(learningRate * Math.Sqrt(1 - Math.Pow(.999, steps)) / (1 - Math.Pow(.9, steps)));
        for (int i = 0; i < weights.Length; i++)
        {
            float g = gradient[i] / count;
            first[i] = .9f * first[i] + .1f * g;
            second[i] = .999f * second[i] + .001f * g * g;
            weights[i] += rate * first[i] / ((float)Math.Sqrt(second[i]) + 1e-8f);
        }
    }

    public void Save(string path)
    {
        string temp = path + ".tmp";
        using (var writer = new BinaryWriter(File.Create(temp)))
        {
            writer.Write(checkpointMagic);
            writer.Write(inputs);
            writer.Write(Episodes);
            writer.Write(steps);
            writer.Write(rng);
            if (checkpointMagic != Magic) writer.Write(actionCount);
            foreach (var vector in new[] { weights, first, second })
                foreach (float value in vector) writer.Write(value);
        }
        for (int attempt = 0; ; attempt++)
        {
            try
            {
                if (File.Exists(path)) File.Replace(temp, path, null);
                else File.Move(temp, path);
                return;
            }
            catch (IOException error) when (attempt < 9 &&
                (error.HResult & 0xffff) is 32 or 33 or 1175 && File.Exists(temp) && File.Exists(path))
            {
                // A concurrent checkpoint reader can briefly block Windows file replacement.
                System.Threading.Thread.Sleep(100);
            }
        }
    }

    public static bool HasCheckpointHeader(string path)
    {
        using var reader = new BinaryReader(File.Open(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete));
        return reader.BaseStream.Length >= sizeof(int) && reader.ReadInt32() == Magic;
    }

    public static DigOnlyPpoPolicy Load(string path, int observationCount, int actionCount = DigFillPolicy.ActionCount) =>
        Load(path, observationCount, actionCount, Magic);

    public static DigOnlyPpoPolicy LoadBucketPivot(string path, int observationCount, int actionCount) =>
        Load(path, observationCount, actionCount, BucketPivotMagic);

    public static DigOnlyPpoPolicy LoadGroundNavigation(string path, int observationCount, int actionCount) =>
        Load(path, observationCount, actionCount, GroundNavigationMagic);

    public static DigOnlyPpoPolicy LoadPivotDriveManager(string path, int observationCount, int actionCount) =>
        Load(path, observationCount, actionCount, PivotDriveManagerMagic);

    static DigOnlyPpoPolicy Load(string path, int observationCount, int actionCount, int expectedMagic)
    {
        using var reader = new BinaryReader(File.Open(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete));
        var policy = new DigOnlyPpoPolicy(observationCount, 1, actionCount, expectedMagic);
        bool hasActionCount = expectedMagic != Magic;
        long expectedLength = (hasActionCount ? 6L : 5L) * sizeof(int) + 3L * sizeof(float) * policy.weights.Length;
        if (reader.BaseStream.Length != expectedLength || reader.ReadInt32() != expectedMagic ||
            reader.ReadInt32() != observationCount)
            throw new InvalidDataException(expectedMagic == FinalMagic ? "Expected a 5-1 FEE checkpoint with 169 inputs and two skills."
                : policy.IsFee ? $"Expected an FEE '{WorksiteJob.Stages[expectedMagic - WorksiteFeeSoil.Magic]}' checkpoint with {observationCount} inputs and {actionCount} actions."
                : policy.IsWorksite ? $"Expected a version3 '{WorksiteJob.Stages[expectedMagic - WorksiteMagic]}' checkpoint with {observationCount} inputs and {actionCount} actions."
                : expectedMagic == PivotDriveManagerMagic ? "Expected a drive/pivot manager PPO checkpoint (MGR1)."
                : expectedMagic == GroundNavigationMagic ? "Expected a unified navigation PPO checkpoint (NAV1)."
                : expectedMagic == BucketPivotMagic ? "Incompatible bucket-pivot PPO checkpoint." : "Incompatible PPO checkpoint.");

        policy.Episodes = reader.ReadInt32();
        policy.steps = reader.ReadInt32();
        policy.rng = reader.ReadUInt32();
        if (hasActionCount && reader.ReadInt32() != actionCount)
            throw new InvalidDataException("Incompatible PPO action count.");
        if (policy.Episodes < 0 || policy.steps < 0 || policy.rng == 0)
            throw new InvalidDataException("Invalid PPO checkpoint state.");

        foreach (var vector in new[] { policy.weights, policy.first, policy.second })
            for (int i = 0; i < vector.Length; i++)
            {
                float value = reader.ReadSingle();
                if (!float.IsFinite(value)) throw new InvalidDataException("Invalid PPO checkpoint value.");
                vector[i] = value;
            }
        return policy;
    }
}
