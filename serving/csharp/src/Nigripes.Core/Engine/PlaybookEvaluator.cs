using Nigripes.Core.Analyzers;
using Nigripes.Core.Contracts;

namespace Nigripes.Core.Engine;

public sealed record PlaybookThresholds(
    float TechP95,
    float TechP90,
    float HybridP95,
    float HybridP90,
    float HybridP05);

/// <summary>
/// Deterministic 5-code Playbook evaluator enforcing stress-tested Phase 1 institutional gates:
///   Code 5 (HardVeto)            : Overnight bottom 5% p_up OR Bedelli/Neg KAP &lt;= -0.8
///   Code 4 (IntradayFastExitVeto): Intraday bottom 5% p_up OR Bedelli/Neg KAP &lt;= -0.8 (entry shield + fast-exit trigger)
///   Code 1 (OvernightSniperSc5)  : Dual-Brain Top 5% + Green XU100 (1d&gt;=0 &amp; 1h&gt;=0) + No Bedelli
///   Code 2 (IntradayShadowSc4)   : Dual-Brain Top 10% + Green XU100 + Positive 5m bar + Non-exhausted (5d&lt;8%) — ALWAYS Shadow
///   Code 3 (Neutral)             : Everything else
/// </summary>
public static class PlaybookEvaluator
{
    public static TickerSignal Evaluate(
        string ticker,
        NewsChannel channel,
        float techPUp,
        float hybridPUp,
        float hybridPDown,
        float hybridPUpStd,
        KapAnalysisResult kap,
        MarketSnapshot market,
        BenchmarkSnapshot bench,
        PlaybookThresholds thresholds,
        bool shadowOvernightSc5,
        string newsId,
        string headline,
        DateTimeOffset nowUtc)
    {
        bool kapBearish = kap.SignalScore <= -0.8f || kap.BedelliPct > 0f;
        bool modelBottom5 = hybridPUp <= thresholds.HybridP05;
        bool hardVeto = modelBottom5 || kapBearish;

        if (hardVeto)
        {
            string vetoWhy = kap.BedelliPct > 0f
                ? $"Bedelli={kap.BedelliPct:P0}"
                : (kap.SignalScore <= -0.8f
                    ? $"KAP_Neg={kap.SignalScore:F2}"
                    : $"Bottom5%_pUp={hybridPUp:F3}<={thresholds.HybridP05:F3}");
            var code = channel == NewsChannel.Intraday
                ? PlaybookCode.IntradayFastExitVeto
                : PlaybookCode.HardVeto;
            return new TickerSignal(
                ticker, channel, code,
                techPUp, hybridPUp, hybridPDown, hybridPUpStd,
                kap.SignalScore, kap.BedelliPct,
                IsShadowOnly: false,
                Reason: $"HARD_VETO({vetoWhy})",
                newsId, headline, nowUtc);
        }

        bool greenXu100 = bench.BenchRet1d >= 0f && bench.BenchRet1h >= 0f;

        if (channel == NewsChannel.Overnight
            && techPUp >= thresholds.TechP95
            && hybridPUp >= thresholds.HybridP95
            && greenXu100)
        {
            return new TickerSignal(
                ticker, channel, PlaybookCode.OvernightSniperSc5,
                techPUp, hybridPUp, hybridPDown, hybridPUpStd,
                kap.SignalScore, kap.BedelliPct,
                IsShadowOnly: shadowOvernightSc5,
                Reason: $"SC5_DUAL_TOP5(tech={techPUp:F3},hyb={hybridPUp:F3},xu1d={bench.BenchRet1d:P2},xu1h={bench.BenchRet1h:P2})",
                newsId, headline, nowUtc);
        }

        if (channel == NewsChannel.Intraday
            && techPUp >= thresholds.TechP90
            && hybridPUp >= thresholds.HybridP90
            && greenXu100
            && market.NewsBarRet > 0f
            && market.Ret5d < 0.08f)
        {
            return new TickerSignal(
                ticker, channel, PlaybookCode.IntradayShadowSc4,
                techPUp, hybridPUp, hybridPDown, hybridPUpStd,
                kap.SignalScore, kap.BedelliPct,
                IsShadowOnly: true, // Always shadow telemetry until N >= 30 live fills
                Reason: $"SC4_INTRA_SHADOW(tech={techPUp:F3},hyb={hybridPUp:F3},nbar={market.NewsBarRet:P2},r5d={market.Ret5d:P2})",
                newsId, headline, nowUtc);
        }

        return new TickerSignal(
            ticker, channel, PlaybookCode.Neutral,
            techPUp, hybridPUp, hybridPDown, hybridPUpStd,
            kap.SignalScore, kap.BedelliPct,
            IsShadowOnly: false,
            Reason: "NEUTRAL",
            newsId, headline, nowUtc);
    }
}
