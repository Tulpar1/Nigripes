using System.Security.Cryptography;
using System.Text;
using Nigripes.Core.Analyzers;
using Nigripes.Core.Contracts;
using Nigripes.Core.Storage;

namespace Nigripes.Core.Filtering;

public sealed record DedupDecision(
    bool Accepted,
    string DropStage,
    string DropReason,
    string? MatchedExistingId = null);

/// <summary>
/// 4-Stage Pre-LLM Deduplication & Noise Filter:
///   Stage 1: Exact hash / URL / ExternalId match in 48h SQLite store (&lt;0.1 ms).
///   Stage 2: Fast lexical Jaccard match (&gt;= 0.70) within 24h BEFORE calling BGE-M3 ONNX (&lt;0.5 ms).
///   Stage 3: Semantic BGE-M3 cosine match (&gt;= 0.85) within 24h (preserves official KAP updates).
///   Stage 4: Pre-LLM cost &amp; routine gate (no intraday, no macro, no routine admin KAP, SQLite LLM cache).
/// </summary>
public sealed class PreLlmDedupFilter
{
    private static readonly HashSet<string> RoutineKapClasses = new(StringComparer.OrdinalIgnoreCase)
    {
        "ODA_GENEL",
        "DIGER_KAP",
    };

    private readonly SqliteSignalStore _store;
    private readonly NigripesOptions _options;

    private long _totalSeen;
    private long _droppedExact;
    private long _droppedLexical;
    private long _droppedSemantic;
    private long _acceptedEvents;
    private long _acceptedMacro;
    private long _sentToLlm;
    private long _llmCacheHits;
    private long _llmSkippedRoutine;
    private long _llmSkippedIntraday;
    private long _llmFailures;

    public PreLlmDedupFilter(SqliteSignalStore store, NigripesOptions options)
    {
        _store = store;
        _options = options;
    }

    public static string ComputeHeadlineHash(string titleFolded, string? url = null, string? externalId = null)
    {
        string canonical = !string.IsNullOrWhiteSpace(externalId)
            ? $"ext:{externalId.Trim()}"
            : (!string.IsNullOrWhiteSpace(url)
                ? $"url:{url.Trim().ToLowerInvariant()}"
                : $"ttl:{titleFolded.Trim()}");

        byte[] bytes = SHA256.HashData(Encoding.UTF8.GetBytes(canonical));
        return Convert.ToHexStringLower(bytes)[..24];
    }

    public static string BuildBucketKey(NormalizedNewsItem item)
    {
        if (item.Scope == NewsScope.Ticker && item.Tickers.Count > 0)
            return $"T:{string.Join(",", item.Tickers.OrderBy(t => t, StringComparer.OrdinalIgnoreCase))}";
        return item.Scope == NewsScope.TrMacro ? "MACRO:TR" : "MACRO:GLOBAL";
    }

    /// <summary>Stage 1 + Stage 2: Runs BEFORE BGE-M3 embedding to save CPU cycles on syndicated copies.</summary>
    public DedupDecision CheckBeforeEmbed(NormalizedNewsItem item, float incomingKapScore)
    {
        Interlocked.Increment(ref _totalSeen);

        var exactSince = item.PublishedAtUtc.AddHours(-_options.ExactDedupWindowHours);
        if (_store.ExistsExact(item.HashKey, item.ExternalId, item.Url, exactSince))
        {
            Interlocked.Increment(ref _droppedExact);
            return new DedupDecision(false, "STAGE1_EXACT", "Exact hash/URL/ExternalId already seen within 48h");
        }

        string bucket = BuildBucketKey(item);
        var windowSince = item.PublishedAtUtc.AddHours(-_options.DedupWindowHours);
        var recent = _store.GetRecentSeen(bucket, windowSince);
        var inTokens = TurkishText.TokenizeForJaccard(item.TitleFolded);

        if (inTokens.Count > 0)
        {
            foreach (var prev in recent)
            {
                var prevTokens = TurkishText.TokenizeForJaccard(prev.TitleFolded);
                double jac = TurkishText.ComputeJaccard(inTokens, prevTokens);
                if (jac < _options.LexicalJaccardThreshold)
                    continue;

                // Preserve Official KAP upgrade over a non-KAP rumor or genuine KAP class/score update
                if (_options.PreserveKapSource && item.IsOfficialKap)
                {
                    bool upgradesRumor = !prev.IsKap;
                    bool classChanged = !string.Equals(prev.DisclosureClass, item.DisclosureClass, StringComparison.OrdinalIgnoreCase);
                    bool scoreChanged = Math.Abs(incomingKapScore - prev.KapScore) >= 0.25f;
                    if (upgradesRumor || classChanged || scoreChanged)
                        continue;
                }

                Interlocked.Increment(ref _droppedLexical);
                return new DedupDecision(
                    false,
                    "STAGE2_LEXICAL",
                    $"Lexical Jaccard={jac:F2} >= {_options.LexicalJaccardThreshold:F2} (duplicate of syndicated news)",
                    prev.HashKey);
            }
        }

        return new DedupDecision(true, "PASS_PRE_EMBED", "Unique through Stage 1 & Stage 2");
    }

    /// <summary>Stage 3: Semantic cosine similarity dedup using L2-normalized BGE-M3 embedding.</summary>
    public DedupDecision CheckSemanticAfterEmbed(
        NormalizedNewsItem item,
        float[] embedding,
        float incomingKapScore)
    {
        string bucket = BuildBucketKey(item);
        var windowSince = item.PublishedAtUtc.AddHours(-_options.DedupWindowHours);
        var recentEmbs = _store.GetRecentEmbeddings(bucket, windowSince);

        foreach (var prev in recentEmbs)
        {
            if (prev.Embedding.Length != embedding.Length)
                continue;
            float cos = DotProduct(embedding, prev.Embedding);
            if (cos < _options.CosineDedupThreshold)
                continue;

            if (_options.PreserveKapSource && item.IsOfficialKap)
            {
                bool upgradesRumor = !prev.IsKap;
                bool classChanged = !string.Equals(prev.DisclosureClass, item.DisclosureClass, StringComparison.OrdinalIgnoreCase);
                bool scoreChanged = Math.Abs(incomingKapScore - prev.KapScore) >= 0.25f;
                if (upgradesRumor || classChanged || scoreChanged)
                    continue;
            }

            Interlocked.Increment(ref _droppedSemantic);
            return new DedupDecision(
                false,
                "STAGE3_SEMANTIC",
                $"Semantic cosine={cos:F3} >= {_options.CosineDedupThreshold:F2} (reworded duplicate)",
                prev.NewsHash);
        }

        // Accept and persist in SQLite for future dedup
        _store.RecordSeen(new SeenNewsRecord(
            item.HashKey,
            item.ExternalId,
            item.Url,
            item.TitleFolded,
            bucket,
            item.IsOfficialKap,
            item.DisclosureClass,
            incomingKapScore,
            item.PublishedAtUtc));
        _store.RecordEmbedding(new RecentEmbeddingRecord(
            bucket,
            item.HashKey,
            item.IsOfficialKap,
            item.DisclosureClass,
            incomingKapScore,
            embedding,
            item.PublishedAtUtc));

        if (item.Scope == NewsScope.Ticker)
            Interlocked.Increment(ref _acceptedEvents);
        else
            Interlocked.Increment(ref _acceptedMacro);

        return new DedupDecision(true, "ACCEPTED", "Passed Stages 1-3");
    }

    /// <summary>Stage 4: Cost &amp; noise gate controlling whether an accepted item may call Qwen-14B Night API.</summary>
    public bool ShouldCallNightLlm(
        NormalizedNewsItem item,
        KapAnalysisResult kap,
        float zsFinDiff,
        out LlmScoreResult? cachedScore,
        out string skipReason)
    {
        cachedScore = null;

        if (!_options.EnableNightLlmApi)
        {
            skipReason = "Night LLM API disabled";
            return false;
        }
        if (item.Channel == NewsChannel.Intraday)
        {
            Interlocked.Increment(ref _llmSkippedIntraday);
            skipReason = "Intraday uses 100% local No-LLM mode";
            return false;
        }
        if (item.Scope != NewsScope.Ticker)
        {
            skipReason = "Macro news never routed to LLM";
            return false;
        }

        // Skip routine administrative KAP filings with zero deterministic signal & near-zero sentiment
        if (item.IsOfficialKap
            && RoutineKapClasses.Contains(item.DisclosureClass)
            && Math.Abs(kap.SignalScore) < 0.01f
            && Math.Abs(zsFinDiff) < 0.03f)
        {
            Interlocked.Increment(ref _llmSkippedRoutine);
            skipReason = $"Routine admin KAP ({item.DisclosureClass}) with zero signal";
            return false;
        }

        // SQLite LLM cache hit prevents double-billing across restarts or re-polls
        var cached = _store.TryGetCachedLlmScore(item.HashKey);
        if (cached is not null)
        {
            Interlocked.Increment(ref _llmCacheHits);
            cachedScore = cached;
            skipReason = "SQLite LLM cache hit";
            return false;
        }

        skipReason = string.Empty;
        return true;
    }

    public void RecordLlmCallResult(bool succeeded)
    {
        if (succeeded)
            Interlocked.Increment(ref _sentToLlm);
        else
            Interlocked.Increment(ref _llmFailures);
    }

    public DedupStats GetStats() => new(
        TotalSeen: Interlocked.Read(ref _totalSeen),
        DroppedExact: Interlocked.Read(ref _droppedExact),
        DroppedLexical: Interlocked.Read(ref _droppedLexical),
        DroppedSemantic: Interlocked.Read(ref _droppedSemantic),
        AcceptedEvents: Interlocked.Read(ref _acceptedEvents),
        AcceptedMacro: Interlocked.Read(ref _acceptedMacro),
        SentToLlm: Interlocked.Read(ref _sentToLlm),
        LlmCacheHits: Interlocked.Read(ref _llmCacheHits),
        LlmSkippedRoutine: Interlocked.Read(ref _llmSkippedRoutine),
        LlmSkippedIntraday: Interlocked.Read(ref _llmSkippedIntraday),
        LlmFailures: Interlocked.Read(ref _llmFailures));

    public static float DotProduct(float[] a, float[] b)
    {
        float sum = 0f;
        int len = Math.Min(a.Length, b.Length);
        for (int i = 0; i < len; i++)
            sum += a[i] * b[i];
        return sum;
    }
}
