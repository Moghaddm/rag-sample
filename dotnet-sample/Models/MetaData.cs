using Microsoft.Extensions.VectorData;

namespace LimsChatRagRedis.Models;

public class MetaData
{
    [VectorStoreRecordData] public required string Answer { get; set; }
    [VectorStoreRecordData] public required List<string> Attachments { get; set; }
    [VectorStoreRecordData] public required string Category { get; set; }
}