using System.Text.Json;
using LimsChatRagRedis.Models;

namespace LimsChatRagRedis.Services;

public static class DataReader
{
    public static List<Faqa> ReadFaQaFromJson()
    {
        var filePath = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "Attachments", "fa_qa.json");
        if (!File.Exists(filePath)) throw new FileNotFoundException("The specified JSON file was not found.", filePath);

        var jsonData = File.ReadAllText(filePath);
        var options = new JsonSerializerOptions
        {
            PropertyNameCaseInsensitive = true,
            DefaultIgnoreCondition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull
        };

        var faqas = JsonSerializer.Deserialize<List<Faqa>>(jsonData, options) ?? [];

        return faqas;
    }
}