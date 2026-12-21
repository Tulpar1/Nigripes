using Nigripes.Core.Contracts;
using Nigripes.Core.Engine;
using Nigripes.Ingestors;

var mode = args.Length > 0 ? args[0] : "--smoke-feeds";
using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(12) };
var sources = DefaultFeedCatalog.CreateAll(http);

if (mode == "--smoke-feeds")
{
    Console.WriteLine($"Testing {sources.Count} live Layer A/B/C feeds...");
    foreach (var src in sources)
    {
        var items = await src.PollAsync(CancellationToken.None);
        string sample = items.Count > 0 ? items[0].Title : "(empty / blocked)";
        Console.WriteLine($"  [{src.Name,-26}] count={items.Count,3} | sample: {sample[..Math.Min(70, sample.Length)]}");
    }
    return;
}

var opts = new NigripesOptions
{
    ConfigDir = Environment.GetEnvironmentVariable("NIGRIPES_CONFIG_DIR") ?? "config",
    ModelsDir = Environment.GetEnvironmentVariable("NIGRIPES_MODELS_DIR") ?? "serving/models",
    SqlitePath = Environment.GetEnvironmentVariable("NIGRIPES_SQLITE_PATH") ?? "nigripes_shadow.sqlite",
    EnableNightLlmApi = !string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("NIGHT_LLM_API_KEY")),
    NightLlmApiKey = Environment.GetEnvironmentVariable("NIGHT_LLM_API_KEY"),
    ShadowOvernightSc5 = true,
};

await using var engine = new NigripesEngine(opts, new NullMarketDataProvider());
engine.OnSignalGenerated += sig =>
    Console.WriteLine($"[{sig.GeneratedAtUtc:HH:mm:ss}] {sig.Ticker,-6} {sig.Channel,-9} CODE={(int)sig.Code} ({sig.Code}) shadow={sig.IsShadowOnly} | {sig.Reason}");

await using var host = new NewsPollingHost(sources, engine);
host.Start();
Console.WriteLine("Nigripes shadow listener running. Press Ctrl+C to stop.");

var exit = new TaskCompletionSource();
Console.CancelKeyPress += (_, e) => { e.Cancel = true; exit.TrySetResult(); };
await exit.Task;
var stats = engine.GetStats();
Console.WriteLine($"Dedup Stats: {stats}");

file sealed class NullMarketDataProvider : IMarketDataProvider
{
    public MarketSnapshot? GetTickerSnapshot(string ticker, DateTimeOffset asOfUtc) => null;
    public BenchmarkSnapshot? GetBenchmarkSnapshot(DateTimeOffset asOfUtc) => null;
}
