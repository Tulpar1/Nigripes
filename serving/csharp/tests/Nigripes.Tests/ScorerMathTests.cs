using Nigripes.Core.Contracts;
using Nigripes.Core.Inference;
using Xunit;

namespace Nigripes.Tests;

public sealed class ScorerMathTests
{
    [Fact]
    public void PlattScaling_IdentityParametersPreserveProbabilities()
    {
        double[] raw = [0.15, 0.25, 0.60];
        var cal = OnnxEnsembleScorer.ApplyLogitPlattScaling(raw, [-1.0, -1.0, -1.0], [0.0, 0.0, 0.0]);
        Assert.InRange(Math.Abs(cal[0] - 0.15f), 0f, 1e-5f);
        Assert.InRange(Math.Abs(cal[1] - 0.25f), 0f, 1e-5f);
        Assert.InRange(Math.Abs(cal[2] - 0.60f), 0f, 1e-5f);
        Assert.InRange(Math.Abs(cal.Sum() - 1f), 0f, 1e-5f);
    }

    [Fact]
    public void LlmImpactSigned_MatchesPythonFormulaExactly()
    {
        var score = new LlmScoreResult(Direction: 2f, Surprise: 2f, Materiality: 3f, IsCatalyst: 1f, PricedIn: 0f, Confidence: 3f);
        // 2 * 3 * (1 + 0.5*2) * (1 - 0.35*0) * (0.5 + 0.25*3) = 6 * 2 * 1 * 1.25 = 15.0
        Assert.InRange(Math.Abs(score.ImpactSigned - 15.0f), 0f, 1e-5f);
    }

    [Fact]
    public void QwenJsonParser_ClampsAndHandlesMarkdownWrap()
    {
        var parsed = QwenNightApiClient.ParseLlmJson("Here is JSON: {\"dir\": 5, \"surp\": 2, \"mat\": 3, \"cat\": 1, \"priced\": 0, \"conf\": 4}");
        Assert.NotNull(parsed);
        Assert.Equal(2f, parsed!.Direction);
        Assert.Equal(3f, parsed.Confidence);
        Assert.Equal(1f, parsed.IsCatalyst);
    }
}
