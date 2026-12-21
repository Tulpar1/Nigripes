namespace Nigripes.Core.Contracts;

/// <summary>
/// Implemented by Kaplan / 7P to feed live 5-minute OHLCV and XU100 snapshots directly in-process.
/// </summary>
public interface IMarketDataProvider
{
    MarketSnapshot? GetTickerSnapshot(string ticker, DateTimeOffset asOfUtc);
    BenchmarkSnapshot? GetBenchmarkSnapshot(DateTimeOffset asOfUtc);
}

public interface INewsSource
{
    string Name { get; }
    TimeSpan PollInterval { get; }
    Task<IReadOnlyList<RawNewsItem>> PollAsync(CancellationToken ct);
}

public interface IEmbedder : IDisposable
{
    int Dimension { get; }
    float[] Embed(string text);
    (float Pos, float Neg, float Diff) ComputeZeroShotFinance(float[] embedding);
}

public interface ILlmScorer
{
    string ModelName { get; }
    Task<LlmScoreResult?> ScoreAsync(NormalizedNewsItem item, CancellationToken ct);
}
