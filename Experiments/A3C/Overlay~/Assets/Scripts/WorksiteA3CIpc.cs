using System;
using System.IO;

// Each worker has one outstanding chunk and one acknowledgement. Files only appear
// under their final name after they have been closed; IDs bind replies to their sender.
public static class WorksiteA3CIpc
{
    public const string ChunkFile = "chunk.bin", AckFile = "ack.bin";
    const int ChunkFormat = 0x31474341, AckFormat = 0x31574341;

    public sealed class Chunk
    {
        public int episode, phase, seed, index, version, steps;
        public bool terminal, success;
        public float totalReward;
        public string end, metricsJson;
        public float[] gradient;
    }

    public sealed class Ack
    {
        public int version;
        public float[] weights;
    }

    public static void WriteChunk(string box, Chunk chunk, int weightCount)
    {
        ValidateChunk(chunk);
        int length = chunk.steps == 0 ? 0 : weightCount;
        if (chunk.gradient == null || chunk.gradient.Length != length)
            throw new InvalidDataException("A3C gradient shape does not match the policy.");
        Publish(Path.Combine(box, ChunkFile), writer => {
            writer.Write(ChunkFormat);
            writer.Write(chunk.episode);
            writer.Write(chunk.phase);
            writer.Write(chunk.seed);
            writer.Write(chunk.index);
            writer.Write(chunk.version);
            writer.Write(chunk.steps);
            writer.Write(chunk.terminal);
            writer.Write(chunk.success);
            writer.Write(chunk.totalReward);
            writer.Write(chunk.end);
            writer.Write(chunk.metricsJson);
            WriteVector(writer, chunk.gradient);
        });
    }

    public static Chunk ReadChunk(string box, int weightCount)
    {
        using var reader = Open(Path.Combine(box, ChunkFile));
        if (reader.ReadInt32() != ChunkFormat) throw new InvalidDataException("Unexpected A3C chunk format.");
        var chunk = new Chunk {
            episode = reader.ReadInt32(), phase = reader.ReadInt32(), seed = reader.ReadInt32(),
            index = reader.ReadInt32(), version = reader.ReadInt32(), steps = reader.ReadInt32(),
            terminal = reader.ReadBoolean(), success = reader.ReadBoolean(), totalReward = reader.ReadSingle(),
            end = reader.ReadString(), metricsJson = reader.ReadString()
        };
        ValidateChunk(chunk);
        chunk.gradient = ReadVector(reader, chunk.steps == 0 ? 0 : weightCount);
        return chunk;
    }

    static void ValidateChunk(Chunk c)
    {
        if (c.episode < 1 || c.index < 1 || c.version < 0 || c.phase < 1 || c.phase > 3 ||
            c.steps < 0 || !float.IsFinite(c.totalReward) || c.end == null || c.metricsJson == null)
            throw new InvalidDataException("Invalid A3C chunk metadata.");
        if (c.terminal ? c.end.Length == 0 || c.metricsJson.Length == 0 :
            c.steps == 0 || c.success || c.end.Length != 0 || c.metricsJson.Length != 0)
            throw new InvalidDataException("Invalid A3C episode boundary.");
    }

    public static void WriteAck(string box, int episode, int index, int version, float[] weights)
    {
        if (episode < 1 || index < 1 || version < 0 || weights == null || weights.Length == 0)
            throw new InvalidDataException("Invalid A3C acknowledgement.");
        Publish(Path.Combine(box, AckFile), writer => {
            writer.Write(AckFormat);
            writer.Write(episode);
            writer.Write(index);
            writer.Write(version);
            WriteVector(writer, weights);
        });
    }

    public static bool TryTakeAck(string box, Chunk expected, int weightCount, out Ack ack)
    {
        ack = null;
        string path = Path.Combine(box, AckFile);
        if (!File.Exists(path)) return false;
        try
        {
            using (var reader = Open(path))
            {
                if (reader.ReadInt32() != AckFormat || reader.ReadInt32() != expected.episode ||
                    reader.ReadInt32() != expected.index)
                    throw new InvalidDataException("A3C acknowledgement does not match its chunk.");
                int version = reader.ReadInt32();
                if (version < expected.version || (expected.steps > 0 && version == expected.version))
                    throw new InvalidDataException("The supervisor did not advance the A3C policy.");
                ack = new Ack { version = version, weights = ReadVector(reader, weightCount) };
            }
            File.Delete(path);
            return true;
        }
        catch (IOException error) when (WorksiteRollout.IsSharingViolation(error))
        {
            ack = null;
            return false;
        }
    }

    static BinaryReader Open(string path) =>
        new BinaryReader(File.Open(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete));

    static void Publish(string path, Action<BinaryWriter> write)
    {
        string tmp = path + ".tmp";
        using (var writer = new BinaryWriter(File.Open(tmp, FileMode.CreateNew, FileAccess.Write, FileShare.None)))
            write(writer);
        WorksiteRollout.RetrySharing(() => File.Move(tmp, path));
    }

    static float[] ReadVector(BinaryReader reader, int expected)
    {
        int size = reader.ReadInt32();
        if (size != expected || size < 0 || reader.BaseStream.Length - reader.BaseStream.Position != (long)size * sizeof(float))
            throw new InvalidDataException("Incomplete or incorrectly sized A3C vector.");
        var result = new float[size];
        for (int i = 0; i < size; i++)
        {
            result[i] = reader.ReadSingle();
            if (!float.IsFinite(result[i])) throw new InvalidDataException("Non-finite A3C vector.");
        }
        return result;
    }

    static void WriteVector(BinaryWriter writer, float[] values)
    {
        writer.Write(values.Length);
        foreach (float v in values)
        {
            if (!float.IsFinite(v)) throw new InvalidDataException("Non-finite A3C vector.");
            writer.Write(v);
        }
    }
}
