using System.Text.Json;
using Nigripes.Core.Analyzers;
using Xunit;

namespace Nigripes.Tests;

public sealed class SectorRouterParityTests
{
    private static string FindRepoConfigDir()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null)
        {
            var candidate = Path.Combine(dir.FullName, "config", "bist_sectors.yaml");
            if (File.Exists(candidate))
                return Path.Combine(dir.FullName, "config");
            dir = dir.Parent;
        }
        throw new FileNotFoundException("Could not locate repo config/ directory");
    }

    [Fact]
    public void SectorCases_MatchPythonGoldenExactly()
    {
        var configDir = FindRepoConfigDir();
        var router = SectorRouter.LoadFromYaml(Path.Combine(configDir, "bist_sectors.yaml"));
        Assert.True(router.SectorCount >= 14);

        var fixturePath = Path.Combine(AppContext.BaseDirectory, "Fixtures", "golden_deterministic.json");
        using var doc = JsonDocument.Parse(File.ReadAllText(fixturePath));

        foreach (var tc in doc.RootElement.GetProperty("sector_cases").EnumerateArray())
        {
            string name = tc.GetProperty("name").GetString()!;
            string title = tc.GetProperty("title").GetString()!;
            string body = tc.GetProperty("body").GetString()!;
            float zs = tc.GetProperty("zs_fin_diff").GetSingle();

            var actualHits = router.ScoreMacroNews(title, body, zs)
                .ToDictionary(h => h.Sector, StringComparer.Ordinal);

            foreach (var expHit in tc.GetProperty("expected_hits").EnumerateArray())
            {
                string sec = expHit.GetProperty("sector").GetString()!;
                Assert.True(actualHits.ContainsKey(sec), $"[{name}] missing sector hit: {sec}");
                var act = actualHits[sec];
                float expDir = expHit.GetProperty("direction_score").GetSingle();
                float expShock = expHit.GetProperty("shock_score").GetSingle();
                Assert.True(Math.Abs(expDir - act.DirectionScore) <= 1e-4f,
                    $"[{name}/{sec}] direction_score exp={expDir}, act={act.DirectionScore}");
                Assert.True(Math.Abs(expShock - act.ShockScore) <= 1e-4f,
                    $"[{name}/{sec}] shock_score exp={expShock}, act={act.ShockScore}");
            }
        }
    }

    [Fact]
    public void RollingSectorShock_DecaysAfter240Minutes()
    {
        var configDir = FindRepoConfigDir();
        var router = SectorRouter.LoadFromYaml(Path.Combine(configDir, "bist_sectors.yaml"));
        var t0 = new DateTimeOffset(2026, 6, 1, 10, 0, 0, TimeSpan.Zero);

        router.RecordMacroNews(t0, "China lifts ban on Turkish poultry exports", "Market reopened", 0.5f);

        var during = router.GetSectorContext("BANVT", t0.AddMinutes(30));
        Assert.True(during.Shock240m > 0f);

        var after = router.GetSectorContext("BANVT", t0.AddMinutes(250));
        Assert.Equal(0f, after.Shock240m);
    }

    [Fact]
    public void TickerAliases_CoversAll101FundamentalsTickers()
    {
        var configDir = FindRepoConfigDir();
        var fund = FundamentalsStore.LoadFromYaml(Path.Combine(configDir, "bist_fundamentals.yaml"));
        var matcher = BistTickerMatcher.LoadFromYaml(Path.Combine(configDir, "bist_ticker_aliases.yaml"));
        Assert.Equal(101, fund.Count);
        Assert.Equal(101, matcher.TickerCount);

        var hits = matcher.ExtractTickers("Türk Hava Yolları rekor yolcu açıkladı", "");
        Assert.Contains("THYAO", hits);

        var engHits = matcher.ExtractTickers("Turkish Airlines expands fleet", "");
        Assert.Contains("THYAO", engHits);
    }
}
