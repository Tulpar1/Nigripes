using System.Collections.Concurrent;
using System.Threading.Channels;
using Nigripes.Core.Analyzers;
using Nigripes.Core.Contracts;
using Nigripes.Core.Filtering;
using Nigripes.Core.Inference;
using Nigripes.Core.Storage;

namespace Nigripes.Core.Engine;

/// <summary>
/// Thread-safe in-process engine library referenced directly by Kaplan / 7P.
/// Processes incoming news on a single BelowNormal background thread so the 1 OCPU ARM host
/// never starves Kaplan's execution loop.
/// </summary>
public sealed class NigripesEngine : IAsyncDisposable
{
    private readonly NigripesOptions _options;
    private readonly TimeZoneInfo _istanbulTz;
    private readonly IMarketDataProvider _market;
    private readonly IEmbedder? _embedder;
    private readonly ILlmScorer? _llmScorer;
    private readonly OnnxEnsembleScorer? _overTech;
    private readonly OnnxEnsembleScorer? _overHybrid;
    private readonly OnnxEnsembleScorer? _intraTech;
    private readonly OnnxEnsembleScorer? _intraHybrid;

    public BistTickerMatcher TickerMatcher { get; }
    public FundamentalsStore Fundamentals { get; }
    public SectorRouter SectorRouter { get; }
    public MacroContextTracker MacroTracker { get; } = new();
    public SqliteSignalStore Store { get; }
    public PreLlmDedupFilter DedupFilter { get; }

    private readonly Channel<RawNewsItem> _queue;
    private readonly ConcurrentDictionary<string, TickerSignal> _latestSignals = new(StringComparer.OrdinalIgnoreCase);
    private readonly CancellationTokenSource _cts = new();
    private readonly Thread _workerThread;
    private readonly TaskCompletionSource _workerDone = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private int _disposed;

    public event Action<TickerSignal>? OnSignalGenerated;
    public event Action<NormalizedNewsItem, DedupDecision>? OnItemDropped;

    public NigripesEngine(
        NigripesOptions options,
        IMarketDataProvider market,
        IEmbedder? embedder = null,
        ILlmScorer? llmScorer = null,
        OnnxEnsembleScorer? overnightTech = null,
        OnnxEnsembleScorer? overnightHybrid = null,
        OnnxEnsembleScorer? intradayTech = null,
        OnnxEnsembleScorer? intradayHybrid = null,
        bool startWorker = true)
    {
        _options = options;
        _istanbulTz = options.ResolveTimeZone();
        _market = market;
        _embedder = embedder;
        _llmScorer = llmScorer;
        _overTech = overnightTech;
        _overHybrid = overnightHybrid;
        _intraTech = intradayTech;
        _intraHybrid = intradayHybrid;

        TickerMatcher = BistTickerMatcher.LoadFromYaml(Path.Combine(options.ConfigDir, "bist_ticker_aliases.yaml"));
        Fundamentals = FundamentalsStore.LoadFromYaml(Path.Combine(options.ConfigDir, "bist_fundamentals.yaml"));
        SectorRouter = SectorRouter.LoadFromYaml(Path.Combine(options.ConfigDir, "bist_sectors.yaml"));
        Store = new SqliteSignalStore(options.SqlitePath);
        DedupFilter = new PreLlmDedupFilter(Store, options);

        _queue = Channel.CreateBounded<RawNewsItem>(new BoundedChannelOptions(Math.Max(16, options.QueueCapacity))
        {
            FullMode = BoundedChannelFullMode.DropOldest,
            SingleReader = true,
            SingleWriter = false,
        });

        _workerThread = new Thread(RunWorkerLoop)
        {
            Name = "Nigripes-SignalWorker",
            IsBackground = true,
            Priority = ThreadPriority.BelowNormal,
        };
        if (startWorker)
            _workerThread.Start();
    }

    public bool Enqueue(RawNewsItem item) => _queue.Writer.TryWrite(item);

    public TickerSignal? GetLatestSignal(string ticker)
    {
        return _latestSignals.TryGetValue(ticker.Trim().ToUpperInvariant(), out var sig) ? sig : null;
    }

    public bool IsHardVetoed(string ticker, TimeSpan maxAge, DateTimeOffset? nowUtc = null)
    {
        var sig = GetLatestSignal(ticker);
        if (sig is null)
            return false;
        if (sig.Code is not (PlaybookCode.HardVeto or PlaybookCode.IntradayFastExitVeto))
            return false;
        var now = nowUtc ?? DateTimeOffset.UtcNow;
        return (now - sig.GeneratedAtUtc) <= maxAge;
    }

    public DedupStats GetStats() => DedupFilter.GetStats();

    public NewsChannel DetermineChannel(DateTimeOffset publishedAtUtc)
    {
        var local = TimeZoneInfo.ConvertTime(publishedAtUtc, _istanbulTz);
        if (local.DayOfWeek is DayOfWeek.Saturday or DayOfWeek.Sunday)
            return NewsChannel.Overnight;
        var t = TimeOnly.FromTimeSpan(local.TimeOfDay);
        return (t >= _options.IntradayStart && t <= _options.IntradayEnd)
            ? NewsChannel.Intraday
            : NewsChannel.Overnight;
    }

    public NormalizedNewsItem Normalize(RawNewsItem raw)
    {
        var titleFolded = TurkishText.FoldTr(raw.Title);
        bool isKap = TurkishText.IsOfficialKapSource(raw.Source);
        string dc = !string.IsNullOrWhiteSpace(raw.DisclosureClass)
            ? raw.DisclosureClass.Trim().ToUpperInvariant()
            : TurkishText.DeriveKapDisclosureClass(raw.Title, raw.Source);

        var tickers = TickerMatcher.ExtractTickers(raw.Title, raw.Body, raw.ExplicitTickers);
        NewsScope scope;
        if (tickers.Count >= 1 && tickers.Count <= _options.MaxTickersPerEvent)
        {
            scope = NewsScope.Ticker;
        }
        else if (raw.ScopeHint.HasValue && raw.ScopeHint.Value != NewsScope.Ticker)
        {
            scope = raw.ScopeHint.Value;
        }
        else
        {
            scope = raw.Language.StartsWith("tr", StringComparison.OrdinalIgnoreCase)
                ? NewsScope.TrMacro
                : NewsScope.GlobalMacro;
        }

        string hashKey = PreLlmDedupFilter.ComputeHeadlineHash(titleFolded, raw.Url, raw.ExternalId);
        string newsId = !string.IsNullOrWhiteSpace(raw.ExternalId) ? raw.ExternalId! : hashKey;

        return new NormalizedNewsItem(
            NewsId: newsId,
            HashKey: hashKey,
            Source: raw.Source,
            Language: raw.Language,
            Title: raw.Title,
            TitleFolded: titleFolded,
            Body: raw.Body,
            PublishedAtUtc: raw.PublishedAtUtc.ToUniversalTime(),
            Channel: DetermineChannel(raw.PublishedAtUtc),
            Scope: scope,
            Tickers: scope == NewsScope.Ticker ? tickers : [],
            IsOfficialKap: isKap,
            DisclosureClass: dc,
            Url: raw.Url,
            ExternalId: raw.ExternalId);
    }

    /// <summary>Processes a single news item synchronously/async through all 4 dedup stages and emits signals.</summary>
    public async Task<IReadOnlyList<TickerSignal>> ProcessItemAsync(RawNewsItem raw, CancellationToken ct = default)
    {
        var item = Normalize(raw);
        var kap = item.IsOfficialKap
            ? KapAnalyzer.Analyze(item.Title, item.Body, item.Source, item.DisclosureClass)
            : KapAnalyzer.Analyze(string.Empty, string.Empty, "non_kap", "NON_KAP");

        // Stage 1 + Stage 2: BEFORE invoking BGE-M3 ONNX embedder
        var preCheck = DedupFilter.CheckBeforeEmbed(item, kap.SignalScore);
        if (!preCheck.Accepted)
        {
            OnItemDropped?.Invoke(item, preCheck);
            return [];
        }

        // Embed once using local CPU INT8 BGE-M3 (if configured)
        string bodySlice = item.Body.Length > _options.MaxBodyCharsForEmbed
            ? item.Body[.._options.MaxBodyCharsForEmbed]
            : item.Body;
        string embedText = $"{item.Title}\n{bodySlice}".Trim();
        float[] embedding = _embedder is not null ? _embedder.Embed(embedText) : [];
        var (zsPos, zsNeg, zsDiff) = _embedder is not null && embedding.Length > 0
            ? _embedder.ComputeZeroShotFinance(embedding)
            : (0f, 0f, 0f);

        // Stage 3: Semantic cosine dedup
        var semCheck = DedupFilter.CheckSemanticAfterEmbed(item, embedding, kap.SignalScore);
        if (!semCheck.Accepted)
        {
            OnItemDropped?.Invoke(item, semCheck);
            return [];
        }

        // Macro / global / sector shock stream (NEVER goes to LLM)
        if (item.Scope != NewsScope.Ticker)
        {
            MacroTracker.Record(item.Scope, item.PublishedAtUtc, zsDiff);
            SectorRouter.RecordMacroNews(item.PublishedAtUtc, item.Title, item.Body, zsDiff);
            return [];
        }

        // Stage 4: Pre-LLM Night API Gate (Intraday = 100% local No-LLM; Overnight = filtered Qwen-14B)
        LlmScoreResult llmScore = LlmScoreResult.Zero;
        LlmScoreResult? cachedScore = null;
        if (_llmScorer is not null
            && DedupFilter.ShouldCallNightLlm(item, kap, zsDiff, out cachedScore, out _))
        {
            var fetched = await _llmScorer.ScoreAsync(item, ct).ConfigureAwait(false);
            if (fetched is not null)
            {
                llmScore = fetched;
                Store.SaveLlmScore(item.HashKey, fetched);
                DedupFilter.RecordLlmCallResult(true);
            }
            else
            {
                DedupFilter.RecordLlmCallResult(false);
            }
        }
        else if (cachedScore is not null)
        {
            llmScore = cachedScore;
        }

        var macroCtx = MacroTracker.GetSnapshot(item.PublishedAtUtc);
        var bench = _market.GetBenchmarkSnapshot(item.PublishedAtUtc) ?? new BenchmarkSnapshot(item.PublishedAtUtc);
        var emitted = new List<TickerSignal>(item.Tickers.Count);

        foreach (var ticker in item.Tickers)
        {
            var mkt = _market.GetTickerSnapshot(ticker, item.PublishedAtUtc) ?? new MarketSnapshot(ticker, item.PublishedAtUtc);
            var secCtx = SectorRouter.GetSectorContext(ticker, item.PublishedAtUtc);
            var fund = Fundamentals.ComputeFeatures(ticker, kap.ContractValueTl, kap.SignalScore);

            var feat = BuildFeatureMap(item, kap, fund, secCtx, macroCtx, mkt, bench, zsPos, zsNeg, zsDiff, llmScore);
            var cats = new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["source"] = item.Source,
                ["disclosureClass"] = item.DisclosureClass,
            };

            var techScorer = item.Channel == NewsChannel.Intraday ? _intraTech : _overTech;
            var hybScorer = item.Channel == NewsChannel.Intraday ? _intraHybrid : _overHybrid;

            float techPUp = techScorer is not null ? techScorer.Predict(feat, cats, null).PUp : 0.5f;
            var hybPred = hybScorer is not null
                ? hybScorer.Predict(feat, cats, embedding)
                : new EnsemblePrediction(0f, 0.5f, 0.5f, 0f);

            var th = new PlaybookThresholds(
                TechP95: techScorer?.Bundle.GetThreshold("tech_p95", 1f) ?? 1f,
                TechP90: techScorer?.Bundle.GetThreshold("tech_p90", 1f) ?? 1f,
                HybridP95: hybScorer?.Bundle.GetThreshold("hybrid_p95", 1f) ?? 1f,
                HybridP90: hybScorer?.Bundle.GetThreshold("hybrid_p90", 1f) ?? 1f,
                HybridP05: hybScorer?.Bundle.GetThreshold("hybrid_p05", 0f) ?? 0f);

            var sig = PlaybookEvaluator.Evaluate(
                ticker, item.Channel,
                techPUp, hybPred.PUp, hybPred.PDown, hybPred.PUpStd,
                kap, mkt, bench, th,
                shadowOvernightSc5: _options.ShadowOvernightSc5,
                newsId: item.NewsId,
                headline: item.Title,
                nowUtc: DateTimeOffset.UtcNow);

            _latestSignals[ticker] = sig;
            Store.LogSignal(sig);
            emitted.Add(sig);
            OnSignalGenerated?.Invoke(sig);
        }

        return emitted;
    }

    private static Dictionary<string, float> BuildFeatureMap(
        NormalizedNewsItem item,
        KapAnalysisResult kap,
        FundamentalFeatures fund,
        SectorContextSnapshot sec,
        MacroContextSnapshot mac,
        MarketSnapshot mkt,
        BenchmarkSnapshot bench,
        float zsPos,
        float zsNeg,
        float zsDiff,
        LlmScoreResult llm)
    {
        float volForKap = item.Channel == NewsChannel.Intraday
            ? Math.Clamp(mkt.NewsBarVolRatio, 0f, 20f)
            : Math.Clamp(mkt.VolAnomaly20, 0f, 20f);

        return new Dictionary<string, float>(StringComparer.Ordinal)
        {
            // Technical features
            ["ret_5m"] = mkt.Ret5m,
            ["ret_15m"] = mkt.Ret15m,
            ["ret_1h"] = mkt.Ret1h,
            ["ret_5d"] = mkt.Ret5d,
            ["vol_anomaly_20"] = mkt.VolAnomaly20,
            ["rel_strength_1h"] = mkt.RelStrength1h,
            ["bench_ret_1h"] = bench.BenchRet1h,
            ["bench_ret_1d"] = bench.BenchRet1d,
            ["bench_ret_5d"] = bench.BenchRet5d,
            ["close_pos_in_bar"] = mkt.ClosePosInBar,
            ["intraday_vwap_dev"] = mkt.IntradayVwapDev,
            ["dist_from_day_high"] = mkt.DistFromDayHigh,
            ["dist_from_5d_high"] = mkt.DistFrom5dHigh,
            ["minutes_since_open"] = mkt.MinutesSinceOpen,
            ["news_bar_ret"] = mkt.NewsBarRet,
            ["news_bar_close_pos"] = mkt.NewsBarClosePos,
            ["news_bar_vol_ratio"] = mkt.NewsBarVolRatio,
            ["opening_gap_ratio"] = mkt.OpeningGapRatio,
            ["first_5m_ret"] = mkt.First5mRet,
            ["first_5m_vol_ratio"] = mkt.First5mVolRatio,
            // Zero-shot BGE-M3
            ["zs_fin_pos"] = zsPos,
            ["zs_fin_neg"] = zsNeg,
            ["zs_fin_diff"] = zsDiff,
            ["ticker_count"] = item.Tickers.Count,
            // KAP deterministic features
            ["kap_is_official"] = kap.IsOfficial,
            ["kap_bedelsiz_pct"] = kap.BedelsizPct,
            ["kap_bedelli_pct"] = kap.BedelliPct,
            ["kap_terp_factor"] = kap.TerpFactor,
            ["kap_spk_stage"] = kap.SpkStage,
            ["kap_contract_rev_pct"] = kap.ContractRevPct,
            ["kap_dividend_signal"] = kap.DividendSignal,
            ["kap_buyback_signal"] = kap.BuybackSignal,
            ["kap_event_polarity"] = kap.EventPolarity,
            ["kap_signal_score"] = kap.SignalScore,
            ["kap_event_strength"] = kap.EventStrength,
            // Fundamentals
            ["fund_log_mcap"] = fund.LogMcap,
            ["fund_free_float_pct"] = fund.FreeFloatPct,
            ["kap_contract_to_mcap"] = fund.ContractToMcap,
            ["kap_float_adj_score"] = fund.FloatAdjScore,
            // Sector & Macro context
            ["sector_macro_sentiment_240m"] = sec.Sentiment240m,
            ["sector_macro_shock_240m"] = sec.Shock240m,
            ["sector_macro_vol_zscore"] = sec.VolZScore,
            ["tr_macro_sent_60m"] = mac.TrSent60m,
            ["tr_macro_shock_60m"] = mac.TrShock60m,
            ["tr_macro_sent_240m"] = mac.TrSent240m,
            ["tr_macro_shock_240m"] = mac.TrShock240m,
            ["global_macro_sent_60m"] = mac.GlobalSent60m,
            ["global_macro_shock_60m"] = mac.GlobalShock60m,
            ["global_macro_sent_240m"] = mac.GlobalSent240m,
            ["global_macro_shock_240m"] = mac.GlobalShock240m,
            // LLM-14B Night API scores (zeroed when intraday)
            ["llm_direction"] = llm.Direction,
            ["llm_surprise"] = llm.Surprise,
            ["llm_materiality"] = llm.Materiality,
            ["llm_is_catalyst"] = llm.IsCatalyst,
            ["llm_priced_in"] = llm.PricedIn,
            ["llm_confidence"] = llm.Confidence,
            ["llm_impact_signed"] = llm.ImpactSigned,
            // Synergy interaction features (matches pipeline/04_train_wf.py)
            ["syn_llm_imp_x_vol"] = llm.ImpactSigned * MathF.Log(1f + Math.Clamp(mkt.VolAnomaly20, 0f, 20f)),
            ["syn_llm_dir_x_first5m"] = llm.Direction * mkt.First5mRet,
            ["syn_llm_dir_x_gap"] = llm.Direction * mkt.OpeningGapRatio,
            ["syn_llm_dir_x_newsbar"] = llm.Direction * mkt.NewsBarRet,
            ["syn_fresh_catalyst"] = llm.Direction * llm.Materiality * (llm.PricedIn < 0.5f ? 1f : 0f),
            ["syn_kap_x_vol"] = kap.SignalScore * MathF.Log(1f + volForKap),
        };
    }

    private void RunWorkerLoop()
    {
        try
        {
            var reader = _queue.Reader;
            var lastPrune = DateTimeOffset.UtcNow;
            while (!_cts.IsCancellationRequested)
            {
                if (!reader.WaitToReadAsync(_cts.Token).AsTask().GetAwaiter().GetResult())
                    break;

                while (reader.TryRead(out var item))
                {
                    try
                    {
                        ProcessItemAsync(item, _cts.Token).GetAwaiter().GetResult();
                    }
                    catch
                    {
                        // Swallow per-item errors so the background worker never crashes Kaplan
                    }
                }

                if (DateTimeOffset.UtcNow - lastPrune > TimeSpan.FromHours(6))
                {
                    Store.PruneOlderThan(DateTimeOffset.UtcNow.AddHours(-_options.ExactDedupWindowHours));
                    lastPrune = DateTimeOffset.UtcNow;
                }
            }
        }
        catch (OperationCanceledException)
        {
            // Normal shutdown
        }
        finally
        {
            _workerDone.TrySetResult();
        }
    }

    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;
        _queue.Writer.TryComplete();
        await _cts.CancelAsync().ConfigureAwait(false);
        if (_workerThread.IsAlive)
            await _workerDone.Task.WaitAsync(TimeSpan.FromSeconds(5)).ConfigureAwait(false);
        _cts.Dispose();
        _embedder?.Dispose();
        _overTech?.Dispose();
        _overHybrid?.Dispose();
        _intraTech?.Dispose();
        _intraHybrid?.Dispose();
        Store.Dispose();
    }
}
