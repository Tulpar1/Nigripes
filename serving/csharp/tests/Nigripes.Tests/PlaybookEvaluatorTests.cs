using Nigripes.Core.Analyzers;
using Nigripes.Core.Contracts;
using Nigripes.Core.Engine;
using Xunit;

namespace Nigripes.Tests;

public sealed class PlaybookEvaluatorTests
{
    private static readonly PlaybookThresholds Th = new(
        TechP95: 0.70f, TechP90: 0.60f,
        HybridP95: 0.72f, HybridP90: 0.62f,
        HybridP05: 0.20f);

    private static readonly KapAnalysisResult CleanKap = KapAnalyzer.Analyze("", "", "non_kap", "NON_KAP");
    private static readonly KapAnalysisResult BedelliKap = KapAnalyzer.Analyze(
        "Bedelli Sermaye Artırımı", "%100 bedelli kararı", "kap", "SERMAYE");

    [Fact]
    public void HardVeto_AlwaysBeatsSc5_OnOvernightAndIntraday()
    {
        var greenBench = new BenchmarkSnapshot(DateTimeOffset.UtcNow, BenchRet1h: 0.01f, BenchRet1d: 0.02f);
        var mkt = new MarketSnapshot("THYAO", DateTimeOffset.UtcNow, NewsBarRet: 0.005f, Ret5d: 0.02f);

        // Even with top-5% scores, Bedelli triggers HardVeto (Code 5) overnight
        var overVeto = PlaybookEvaluator.Evaluate(
            "THYAO", NewsChannel.Overnight, 0.90f, 0.90f, 0.05f, 0.01f,
            BedelliKap, mkt, greenBench, Th, shadowOvernightSc5: true, "n1", "Bedelli", DateTimeOffset.UtcNow);
        Assert.Equal(PlaybookCode.HardVeto, overVeto.Code);
        Assert.False(overVeto.IsShadowOnly);

        // On Intraday, bottom 5% triggers IntradayFastExitVeto (Code 4)
        var intraVeto = PlaybookEvaluator.Evaluate(
            "THYAO", NewsChannel.Intraday, 0.50f, 0.15f, 0.70f, 0.02f,
            CleanKap, mkt, greenBench, Th, shadowOvernightSc5: true, "n2", "Neg", DateTimeOffset.UtcNow);
        Assert.Equal(PlaybookCode.IntradayFastExitVeto, intraVeto.Code);
    }

    [Fact]
    public void OvernightSc5_And_IntradayShadowSc4_EmitCorrectCodes()
    {
        var greenBench = new BenchmarkSnapshot(DateTimeOffset.UtcNow, BenchRet1h: 0.005f, BenchRet1d: 0.01f);
        var mkt = new MarketSnapshot("ASELS", DateTimeOffset.UtcNow, NewsBarRet: 0.004f, Ret5d: 0.03f);

        var sc5 = PlaybookEvaluator.Evaluate(
            "ASELS", NewsChannel.Overnight, 0.75f, 0.78f, 0.10f, 0.02f,
            CleanKap, mkt, greenBench, Th, shadowOvernightSc5: true, "n3", "Contract", DateTimeOffset.UtcNow);
        Assert.Equal(PlaybookCode.OvernightSniperSc5, sc5.Code);
        Assert.True(sc5.IsShadowOnly);

        var sc4 = PlaybookEvaluator.Evaluate(
            "ASELS", NewsChannel.Intraday, 0.65f, 0.66f, 0.15f, 0.02f,
            CleanKap, mkt, greenBench, Th, shadowOvernightSc5: false, "n4", "Intra", DateTimeOffset.UtcNow);
        Assert.Equal(PlaybookCode.IntradayShadowSc4, sc4.Code);
        Assert.True(sc4.IsShadowOnly); // Always shadow!

        var redBench = new BenchmarkSnapshot(DateTimeOffset.UtcNow, BenchRet1h: -0.005f, BenchRet1d: 0.01f);
        var neutral = PlaybookEvaluator.Evaluate(
            "ASELS", NewsChannel.Overnight, 0.90f, 0.90f, 0.05f, 0.01f,
            CleanKap, mkt, redBench, Th, shadowOvernightSc5: false, "n5", "RedXU", DateTimeOffset.UtcNow);
        Assert.Equal(PlaybookCode.Neutral, neutral.Code);
    }
}
