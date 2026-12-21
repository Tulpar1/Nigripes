using Microsoft.Data.Sqlite;
using Nigripes.Core.Contracts;
using Nigripes.Core.Engine;
using Xunit;

namespace Nigripes.Tests;

public sealed class PreLlmDedupFilterTests : IDisposable
{
    private readonly string _dbPath = Path.Combine(Path.GetTempPath(), $"nigripes_test_{Guid.NewGuid():N}.sqlite");
    private readonly string _configDir;

    public PreLlmDedupFilterTests()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "config", "bist_sectors.yaml")))
            dir = dir.Parent;
        _configDir = Path.Combine(dir!.FullName, "config");
    }

    public void Dispose()
    {
        SqliteConnection.ClearAllPools();
        foreach (var suffix in new[] { "", "-wal", "-shm" })
        {
            var p = _dbPath + suffix;
            if (File.Exists(p))
            {
                try { File.Delete(p); } catch { /* ignore temp cleanup races */ }
            }
        }
    }

    [Fact]
    public async Task SyndicatedHeadlines_DroppedBeforeEmbedderAndLlm()
    {
        var embedder = new CountingEmbedder([1f, 0f, 0f, 0f]);
        var llm = new CountingLlm();
        var opts = new NigripesOptions
        {
            ConfigDir = _configDir,
            SqlitePath = _dbPath,
            EnableNightLlmApi = true,
            LexicalJaccardThreshold = 0.65,
        };

        await using var engine = new NigripesEngine(opts, new DummyMarket(), embedder, llm, startWorker: false);
        var nightUtc = new DateTimeOffset(2026, 6, 1, 18, 30, 0, TimeSpan.Zero); // 21:30 TRT -> Overnight

        // 1. First article (AA)
        var s1 = await engine.ProcessItemAsync(new RawNewsItem(
            "aa_ekonomi", "tr",
            "ASELSAN yeni savunma sözleşmesi imzaladı tutar 250 milyon dolar",
            "Detay...", nightUtc, Url: "https://aa.com.tr/1"));

        // 2. Syndicated copy (BloombergHT) — near-identical wording -> dropped in Stage 2 BEFORE embedder!
        var s2 = await engine.ProcessItemAsync(new RawNewsItem(
            "bloomberght", "tr",
            "ASELSAN yeni savunma sözleşmesi imzaladı tutar 250 milyon dolar oldu",
            "Detay...", nightUtc.AddMinutes(5), Url: "https://bloomberght.com/2"));

        // 3. Exact URL duplicate -> dropped in Stage 1!
        var s3 = await engine.ProcessItemAsync(new RawNewsItem(
            "aa_ekonomi", "tr",
            "ASELSAN yeni savunma sözleşmesi imzaladı tutar 250 milyon dolar",
            "Detay...", nightUtc.AddMinutes(10), Url: "https://aa.com.tr/1"));

        Assert.Single(s1);
        Assert.Empty(s2);
        Assert.Empty(s3);
        Assert.Equal(1, embedder.CallCount); // Stage 1 & 2 blocked copies BEFORE BGE-M3!
        Assert.Equal(1, llm.CallCount);      // Only 1 LLM call made!

        var stats = engine.GetStats();
        Assert.Equal(1, stats.DroppedExact);
        Assert.Equal(1, stats.DroppedLexical);
    }

    [Fact]
    public async Task OfficialKap_PreservedOverPriorRumorAndSemanticDuplicateDropped()
    {
        var embedder = new CountingEmbedder([0.8f, 0.6f, 0f, 0f]); // identical normalized vector -> cos=1.0
        var llm = new CountingLlm();
        var opts = new NigripesOptions
        {
            ConfigDir = _configDir,
            SqlitePath = _dbPath,
            EnableNightLlmApi = true,
            PreserveKapSource = true,
            CosineDedupThreshold = 0.85f,
        };

        await using var engine = new NigripesEngine(opts, new DummyMarket(), embedder, llm, startWorker: false);
        var nightUtc = new DateTimeOffset(2026, 6, 1, 19, 0, 0, TimeSpan.Zero);

        // Non-KAP rumor
        await engine.ProcessItemAsync(new RawNewsItem(
            "ekonomim", "tr", "THYAO dev uçak siparişi gündemde", "Detay", nightUtc, Url: "https://ekonomim.com/1"));

        // Completely reworded non-KAP copy -> same semantic embedding -> Stage 3 drops it!
        var dup = await engine.ProcessItemAsync(new RawNewsItem(
            "bloomberght", "tr", "Türk Hava Yolları filosunu büyütmek için masada", "Detay", nightUtc.AddMinutes(3), Url: "https://bht.com/2"));
        Assert.Empty(dup);

        // Official KAP confirmation with same semantic meaning -> PRESERVED because preserve_kap_source=true!
        var kap = await engine.ProcessItemAsync(new RawNewsItem(
            "kap", "tr", "Yeni İş İlişkisi — THYAO Boeing Alım Anlaşması", "5 milyon EUR sözleşme",
            nightUtc.AddMinutes(10), Url: "https://kap.org.tr/tr/Bildirim/123", ExternalId: "kap:123",
            DisclosureClass: "YENI_IS", ExplicitTickers: ["THYAO"]));
        Assert.Single(kap);
        Assert.Equal(1, engine.GetStats().DroppedSemantic);
    }

    [Fact]
    public async Task IntradayAndRoutineKap_NeverCallNightLlm()
    {
        var embedder = new SequentialEmbedder();
        var llm = new CountingLlm();
        var opts = new NigripesOptions
        {
            ConfigDir = _configDir,
            SqlitePath = _dbPath,
            EnableNightLlmApi = true,
        };

        await using var engine = new NigripesEngine(opts, new DummyMarket(), embedder, llm, startWorker: false);

        // Intraday: 11:00 TRT = 08:00 UTC
        var intradayUtc = new DateTimeOffset(2026, 6, 1, 8, 0, 0, TimeSpan.Zero);
        await engine.ProcessItemAsync(new RawNewsItem(
            "kap", "tr", "Yeni İş İlişkisi İhale Kazanımı", "Yıllık hasılata oranı %20",
            intradayUtc, ExternalId: "kap:intra1", DisclosureClass: "YENI_IS", ExplicitTickers: ["ASELS"]));

        // Overnight routine admin KAP with zero signal
        var nightUtc = new DateTimeOffset(2026, 6, 1, 19, 30, 0, TimeSpan.Zero);
        await engine.ProcessItemAsync(new RawNewsItem(
            "kap", "tr", "Genel Kurul Adres Değişikliği Bildirimi", "İmza sirküleri güncellendi.",
            nightUtc, ExternalId: "kap:routine1", DisclosureClass: "ODA_GENEL", ExplicitTickers: ["ASELS"]));

        // Overnight macro news -> NEVER routed to LLM
        await engine.ProcessItemAsync(new RawNewsItem(
            "cnbc_markets", "en", "Federal Reserve leaves interest rates unchanged", "Global macro update",
            nightUtc, Url: "https://cnbc.com/fed1", ScopeHint: NewsScope.GlobalMacro));

        Assert.Equal(0, llm.CallCount);
        Assert.Equal(1, engine.GetStats().LlmSkippedIntraday);
        Assert.Equal(1, engine.GetStats().LlmSkippedRoutine);
    }

    private sealed class CountingEmbedder(float[] vec) : IEmbedder
    {
        public int CallCount;
        public int Dimension => vec.Length;
        public float[] Embed(string text) { Interlocked.Increment(ref CallCount); return (float[])vec.Clone(); }
        public (float Pos, float Neg, float Diff) ComputeZeroShotFinance(float[] embedding) => (0f, 0f, 0f);
        public void Dispose() { }
    }

    private sealed class SequentialEmbedder : IEmbedder
    {
        private int _i;
        public int Dimension => 4;
        public float[] Embed(string text)
        {
            int idx = Interlocked.Increment(ref _i) % 4;
            var v = new float[4];
            v[idx] = 1f;
            return v;
        }
        public (float Pos, float Neg, float Diff) ComputeZeroShotFinance(float[] embedding) => (0f, 0f, 0f);
        public void Dispose() { }
    }

    private sealed class CountingLlm : ILlmScorer
    {
        public int CallCount;
        public string ModelName => "mock-qwen-14b";
        public Task<LlmScoreResult?> ScoreAsync(NormalizedNewsItem item, CancellationToken ct)
        {
            Interlocked.Increment(ref CallCount);
            return Task.FromResult<LlmScoreResult?>(new LlmScoreResult(1f, 2f, 2f, 1f, 0f, 2f, ModelName));
        }
    }

    private sealed class DummyMarket : IMarketDataProvider
    {
        public MarketSnapshot? GetTickerSnapshot(string ticker, DateTimeOffset asOfUtc) => new(ticker, asOfUtc);
        public BenchmarkSnapshot? GetBenchmarkSnapshot(DateTimeOffset asOfUtc) => new(asOfUtc);
    }
}
