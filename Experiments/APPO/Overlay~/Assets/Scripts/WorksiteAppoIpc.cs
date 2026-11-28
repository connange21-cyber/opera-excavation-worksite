using System;
using System.Collections.Generic;
using System.IO;

public static class WorksiteAppoIpc
{
    const int ChunkFormat = 0x32525041, WeightsFormat = 0x31575041;

    public sealed class Chunk
    {
        public int episode, phase, seed, index, version;
        public bool terminal, success;
        public string stage, end, metricsJson;
        public float totalReward;
        public DigOnlyPpoPolicy.AppoRollout rollout;
    }

    public static string ChunkPath(string box, int episode, int index) =>
        Path.Combine(box, $"segment-{episode:D8}-{index:D6}.bin");

    // One writer per sequence number; Move publishes a complete file or fails on a duplicate.
    public static void WriteChunk(string box, Chunk chunk)
    {
        string path = ChunkPath(box, chunk.episode, chunk.index);
        using (var writer = Create(path + ".tmp"))
        {
            writer.Write(ChunkFormat);
            writer.Write(chunk.stage);
            writer.Write(chunk.episode);
            writer.Write(chunk.phase);
            writer.Write(chunk.seed);
            writer.Write(chunk.index);
            writer.Write(chunk.version);
            writer.Write(chunk.terminal);
            writer.Write(chunk.success);
            writer.Write(chunk.totalReward);
            writer.Write(chunk.end);
            writer.Write(chunk.metricsJson);
            writer.Write(chunk.rollout.Steps.Count);
            foreach (var step in chunk.rollout.Steps)
            {
                writer.Write(step.Action);
                writer.Write(step.LogProbability);
                writer.Write(step.Reward);
                writer.Write(step.DurationSeconds);
                WriteObservation(writer, step.Observation);
            }
            if (!chunk.terminal) WriteObservation(writer, chunk.rollout.BootstrapObservation);
        }
        WorksiteRollout.RetrySharing(() => File.Move(path + ".tmp", path));
    }

    public static Chunk ReadChunk(string path, int maxSteps, WorksiteJob job)
    {
        using var reader = Open(path);
        if (reader.ReadInt32() != ChunkFormat) throw new InvalidDataException("Unknown APPO rollout format.");
        var chunk = new Chunk {
            stage = reader.ReadString(), episode = reader.ReadInt32(), phase = reader.ReadInt32(), seed = reader.ReadInt32(),
            index = reader.ReadInt32(), version = reader.ReadInt32(), terminal = reader.ReadBoolean(),
            success = reader.ReadBoolean(), totalReward = Finite(reader),
            end = reader.ReadString(), metricsJson = reader.ReadString()
        };
        int count = reader.ReadInt32();
        if (chunk.episode != job.episode || chunk.seed != job.seed || chunk.index < 1 ||
            chunk.stage != job.stage || chunk.phase != job.phase || chunk.version < 0 ||
            count < 0 || count > maxSteps || (!chunk.terminal && count != maxSteps) ||
            (chunk.terminal ? chunk.end.Length == 0 || chunk.metricsJson.Length == 0 :
                chunk.end.Length != 0 || chunk.metricsJson.Length != 0 || chunk.success))
            throw new InvalidDataException("Invalid APPO rollout boundary.");
        long words = (long)count * (WorksiteJob.Inputs + 4) + (chunk.terminal ? 0 : WorksiteJob.Inputs);
        if (reader.BaseStream.Length - reader.BaseStream.Position != words * sizeof(float))
            throw new InvalidDataException("APPO rollout data has an unexpected size.");
        var steps = new List<DigOnlyPpoPolicy.Step>(count);
        int actions = WorksiteJob.Actions(job.stage);
        for (int i = 0; i < count; i++)
        {
            var step = new DigOnlyPpoPolicy.Step {
                Action = reader.ReadInt32(), LogProbability = Finite(reader), Reward = Finite(reader),
                DurationSeconds = Finite(reader), Observation = ReadValues(reader, WorksiteJob.Inputs)
            };
            if (step.Action < 0 || step.Action >= actions || step.LogProbability > .00001f || step.DurationSeconds <= 0f)
                throw new InvalidDataException("Invalid APPO action, duration, or behavior log probability.");
            steps.Add(step);
        }
        chunk.rollout = new DigOnlyPpoPolicy.AppoRollout {
            Steps = steps, BootstrapObservation = chunk.terminal ? null : ReadValues(reader, WorksiteJob.Inputs)
        };
        return chunk;
    }

    // All workers read the same immutable snapshot. Replacement preserves any readers'
    // open handles, so a worker always receives weights and version from the same update.
    public static void PublishWeights(string path, int version, float[] weights)
    {
        if (version < 0 || weights == null || weights.Length == 0)
            throw new InvalidDataException("Invalid APPO weight snapshot.");
        string pending = path + ".tmp";
        using (var writer = Create(pending))
        {
            writer.Write(WeightsFormat);
            writer.Write(version);
            writer.Write(weights.Length);
            foreach (float v in weights)
            {
                if (!float.IsFinite(v)) throw new InvalidDataException("Non-finite APPO policy weight.");
                writer.Write(v);
            }
        }
        WorksiteRollout.RetrySharing(() => {
            if (File.Exists(path)) File.Replace(pending, path, null);
            else File.Move(pending, path);
        });
    }

    public static bool TryGetNewWeights(string path, int previous, int weightCount, out int version, out float[] weights)
    {
        version = previous;
        weights = null;
        try
        {
            using var reader = Open(path);
            if (reader.ReadInt32() != WeightsFormat) throw new InvalidDataException("Unknown APPO weight format.");
            int published = reader.ReadInt32();
            if (published <= previous) return false;
            if (reader.ReadInt32() != weightCount ||
                reader.BaseStream.Length - reader.BaseStream.Position != (long)weightCount * sizeof(float))
                throw new InvalidDataException("APPO policy shape mismatch.");
            weights = ReadValues(reader, weightCount);
            version = published;
            return true;
        }
        catch (IOException error) when (error is FileNotFoundException || WorksiteRollout.IsSharingViolation(error))
        {
            // A replacing publisher can temporarily hide the path from a new reader.
            // The actor still owns a complete policy and retries at its next segment.
            return false;
        }
    }

    static BinaryWriter Create(string path) =>
        new BinaryWriter(File.Open(path, FileMode.CreateNew, FileAccess.Write, FileShare.None));

    static BinaryReader Open(string path) =>
        new BinaryReader(File.Open(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete));

    static float Finite(BinaryReader reader)
    {
        float value = reader.ReadSingle();
        if (!float.IsFinite(value)) throw new InvalidDataException("Non-finite APPO rollout or weight value.");
        return value;
    }

    static float[] ReadValues(BinaryReader reader, int size)
    {
        var values = new float[size];
        for (int i = 0; i < size; i++) values[i] = Finite(reader);
        return values;
    }

    static void WriteObservation(BinaryWriter writer, float[] observation)
    {
        if (observation == null || observation.Length != WorksiteJob.Inputs)
            throw new InvalidDataException("APPO observation length mismatch.");
        foreach (float v in observation) writer.Write(v);
    }
}
