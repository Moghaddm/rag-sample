using System.ClientModel;
using LimsChatRagRedis.Models;
using LimsChatRagRedis.Services;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.VectorData;
using Microsoft.SemanticKernel;
using OpenAI;

const string apiKey = "";
const string embeddingModel = "text-embedding-3-small";
const string promptModel = "gpt-4o-mini";
var aiClient = new OpenAIClient(new ApiKeyCredential(apiKey), new OpenAIClientOptions { Endpoint = new Uri("https://api.avalapis.ir/v1") });

var builder = WebApplication.CreateBuilder(args);
builder.Services.AddOpenApi();
builder.Services.AddCors(options =>
{
    options.AddPolicy("AllowAll", policyBuilder =>
    {
        policyBuilder
            .AllowAnyOrigin()
            .AllowAnyHeader()
            .AllowAnyMethod();
    });
});

var redisConnection = Environment.GetEnvironmentVariable("REDIS_CONNECTION") ?? "localhost:6379";

builder.Services
    .AddVectorStoreTextSearch<Faqa>()
    .AddRedisVectorStore(redisConnection);

builder.Services.AddSingleton<DataUploader>(x => new DataUploader(x.GetRequiredService<IVectorStore>(), aiClient));
builder.Services.AddSingleton<SearchService>(_ => new SearchService(aiClient));

var app = builder.Build();

app.UseCors("AllowAll");

if (app.Environment.IsDevelopment()) app.MapOpenApi();

app.UseHttpsRedirection();

var faqas = DataReader.ReadFaQaFromJson();
var dataUploader = app.Services.GetRequiredService<DataUploader>();
await dataUploader.UploadAsync("faqas", embeddingModel, faqas, CancellationToken.None);

var searchService = app.Services.GetRequiredService<SearchService>();

app.MapPost("/",
    async ([FromBody] SendRequest request) =>
    {
        var result = await searchService.SearchAsync(request.Query, embeddingModel, promptModel, CancellationToken.None);
        return new ActionResult<string>(result);
    });

app.Run();