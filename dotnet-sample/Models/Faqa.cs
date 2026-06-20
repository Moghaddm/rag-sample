using Microsoft.Extensions.VectorData;

namespace LimsChatRagRedis.Models;

public sealed class Faqa
{
    [VectorStoreRecordKey] public required string Id { get; set; }

    [VectorStoreRecordData] public required string Document { get; set; }

    [VectorStoreRecordVector(1536)] public ReadOnlyMemory<float> EmbeddedDocument { get; set; }

    [VectorStoreRecordData] public required MetaData MetaData { get; set; }
}