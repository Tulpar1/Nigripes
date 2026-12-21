namespace Nigripes.Core.Contracts;

public enum NewsChannel
{
    Intraday,
    Overnight,
}

public enum NewsScope
{
    Ticker,
    TrMacro,
    GlobalMacro,
}

public sealed record RawNewsItem(
    string Source,
    string Language,
    string Title,
    string Body,
    DateTimeOffset PublishedAtUtc,
    string? Url = null,
    string? ExternalId = null,
    string? DisclosureClass = null,
    IReadOnlyList<string>? ExplicitTickers = null,
    NewsScope? ScopeHint = null);

public sealed record NormalizedNewsItem(
    string NewsId,
    string HashKey,
    string Source,
    string Language,
    string Title,
    string TitleFolded,
    string Body,
    DateTimeOffset PublishedAtUtc,
    NewsChannel Channel,
    NewsScope Scope,
    IReadOnlyList<string> Tickers,
    bool IsOfficialKap,
    string DisclosureClass,
    string? Url,
    string? ExternalId);

public sealed record LlmScoreResult(
    float Direction,
    float Surprise,
    float Materiality,
    float IsCatalyst,
    float PricedIn,
    float Confidence,
    string ModelName = "Qwen/Qwen2.5-14B-Instruct")
{
    public float ImpactSigned =>
        Direction
        * Materiality
        * (1f + 0.5f * Surprise)
        * (1f - 0.35f * PricedIn)
        * (0.5f + 0.25f * Confidence);

    public static LlmScoreResult Zero { get; } = new(0f, 0f, 0f, 0f, 0f, 0f, "none");
}

public sealed record MarketSnapshot(
    string Ticker,
    DateTimeOffset AsOfUtc,
    float Ret5m = 0f,
    float Ret15m = 0f,
    float Ret1h = 0f,
    float Ret5d = 0f,
    float VolAnomaly20 = 0f,
    float RelStrength1h = 0f,
    float ClosePosInBar = 0.5f,
    float IntradayVwapDev = 0f,
    float DistFromDayHigh = 0f,
    float DistFrom5dHigh = 0f,
    float MinutesSinceOpen = 0f,
    float NewsBarRet = 0f,
    float NewsBarClosePos = 0.5f,
    float NewsBarVolRatio = 1f,
    float OpeningGapRatio = 0f,
    float First5mRet = 0f,
    float First5mVolRatio = 1f);

public sealed record BenchmarkSnapshot(
    DateTimeOffset AsOfUtc,
    float BenchRet1h = 0f,
    float BenchRet1d = 0f,
    float BenchRet5d = 0f);

public sealed record SectorContextSnapshot(
    string Sector,
    float Sentiment240m,
    float Shock240m,
    float VolZScore);

public sealed record MacroContextSnapshot(
    float TrSent60m,
    float TrShock60m,
    float TrSent240m,
    float TrShock240m,
    float GlobalSent60m,
    float GlobalShock60m,
    float GlobalSent240m,
    float GlobalShock240m);

public sealed record TickerSignal(
    string Ticker,
    NewsChannel Channel,
    PlaybookCode Code,
    float TechPUp,
    float HybridPUp,
    float HybridPDown,
    float HybridPUpStd,
    float KapSignalScore,
    float KapBedelliPct,
    bool IsShadowOnly,
    string Reason,
    string NewsId,
    string Headline,
    DateTimeOffset GeneratedAtUtc);

public sealed record DedupStats(
    long TotalSeen,
    long DroppedExact,
    long DroppedLexical,
    long DroppedSemantic,
    long AcceptedEvents,
    long AcceptedMacro,
    long SentToLlm,
    long LlmCacheHits,
    long LlmSkippedRoutine,
    long LlmSkippedIntraday,
    long LlmFailures);
