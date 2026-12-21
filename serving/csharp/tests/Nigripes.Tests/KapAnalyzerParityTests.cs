using System.Text.Json;
using Nigripes.Core.Analyzers;
using Xunit;

namespace Nigripes.Tests;

public sealed class KapAnalyzerParityTests
{
    private static JsonDocument LoadFixture()
    {
        var path = Path.Combine(AppContext.BaseDirectory, "Fixtures", "golden_deterministic.json");
        return JsonDocument.Parse(File.ReadAllText(path));
    }

    [Fact]
    public void KapCases_MatchPythonGoldenExactly()
    {
        using var doc = LoadFixture();
        foreach (var tc in doc.RootElement.GetProperty("kap_cases").EnumerateArray())
        {
            string name = tc.GetProperty("name").GetString()!;
            string source = tc.GetProperty("source").GetString()!;
            string dc = tc.GetProperty("disclosure_class").GetString()!;
            string title = tc.GetProperty("title").GetString()!;
            string body = tc.GetProperty("body").GetString()!;
            string expectedDc = tc.GetProperty("expected_disclosure_class").GetString()!;
            var exp = tc.GetProperty("expected");

            string actualDc = TurkishText.DeriveKapDisclosureClass(title, source);
            Assert.True(expectedDc == actualDc, $"[{name}] disclosureClass mismatch: exp={expectedDc}, act={actualDc}");

            var res = KapAnalyzer.Analyze(title, body, source, dc);
            Assert.True(exp.GetProperty("event_type").GetString() == res.EventType,
                $"[{name}] event_type mismatch: exp={exp.GetProperty("event_type").GetString()}, act={res.EventType}");

            void Close(string field, float actual, float tol = 1e-4f)
            {
                float expected = exp.GetProperty(field).GetSingle();
                Assert.True(Math.Abs(expected - actual) <= tol,
                    $"[{name}] {field} mismatch: exp={expected}, act={actual}");
            }

            Close("kap_is_official", res.IsOfficial);
            Close("kap_bedelsiz_pct", res.BedelsizPct);
            Close("kap_bedelli_pct", res.BedelliPct);
            Close("kap_terp_factor", res.TerpFactor);
            Close("kap_spk_stage", res.SpkStage);
            Close("kap_contract_rev_pct", res.ContractRevPct);
            Close("kap_contract_value_tl", res.ContractValueTl, tol: 100f);
            Close("kap_dividend_signal", res.DividendSignal);
            Close("kap_buyback_signal", res.BuybackSignal);
            Close("kap_event_polarity", res.EventPolarity);
            Close("kap_signal_score", res.SignalScore);
            Close("kap_event_strength", res.EventStrength);
        }
    }

    [Fact]
    public void TerpCases_MatchPythonGoldenExactly()
    {
        using var doc = LoadFixture();
        foreach (var tc in doc.RootElement.GetProperty("terp_cases").EnumerateArray())
        {
            double actual = KapAnalyzer.ComputeTerp(
                tc.GetProperty("cum_price").GetDouble(),
                tc.GetProperty("bedelli_ratio").GetDouble(),
                tc.GetProperty("bedelsiz_ratio").GetDouble(),
                tc.GetProperty("rights_price").GetDouble(),
                tc.GetProperty("cash_dividend").GetDouble());
            double expected = tc.GetProperty("expected").GetDouble();
            Assert.InRange(Math.Abs(expected - actual), 0.0, 1e-6);
        }
    }
}
