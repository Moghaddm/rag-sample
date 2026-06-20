using LimsChatRagRedis.Models;
using Microsoft.Extensions.VectorData;
using OpenAI;

namespace LimsChatRagRedis.Services;

#pragma warning disable SKEXP0001
public class DataUploader(IVectorStore vectorStore, OpenAIClient aiClient)
#pragma warning restore SKEXP0001
{
    public async Task UploadAsync(
        string collectionName,
        string aiEmbeddingModel,
        List<Faqa> fAqAs,
        CancellationToken cancellationToken
    )
    {
        var collection = vectorStore.GetCollection<string, Faqa>(collectionName);
        await collection.CreateCollectionIfNotExistsAsync(cancellationToken);

        await Parallel.ForEachAsync(fAqAs, cancellationToken, async (fAqA, token) =>
        {
            var embedding = await aiClient.GetEmbeddingClient(aiEmbeddingModel)
                .GenerateEmbeddingAsync(fAqA.Document, cancellationToken: token);

            fAqA.EmbeddedDocument = embedding.Value.ToFloats();

            await collection.UpsertAsync(fAqA, token);
        });
    }
}