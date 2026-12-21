using System.Text.RegularExpressions;
using Nigripes.Core.Contracts;
using YamlDotNet.Serialization;
using YamlDotNet.Serialization.NamingConventions;

namespace Nigripes.Core.Analyzers;

public sealed record SectorHit(
    string Sector,
    IReadOnlyList<string> Tickers,
    float DirectionScore,
    float ShockScore,
    IReadOnlyList<string> MatchedTerms);

/// <summary>
/// Thread-safe C# port of pipeline/sector_router.py with causal 240m rolling sentiment/shock
/// and 30-day rolling 1h-count z-score tracking per BIST sector.
/// </summary>
public sealed class SectorRouter
{
    private readonly Dictionary<string, SectorSpec> _sectors;
    private readonly Dictionary<string, string> _tickerToSector;
    private readonly Dictionary<string, List<(DateTimeOffset TsUtc, float Sent)>> _history = new(StringComparer.Ordinal);
    private readonly Lock _gate = new();

    public int SectorCount => _sectors.Count;

    private sealed record SectorSpec(
        string Name,
        string[] Tickers,
        Regex KwRegex,
        string[] KwTerms,
        Regex? PosRegex,
        Regex? NegRegex);

    private SectorRouter(Dictionary<string, SectorSpec> sectors, Dictionary<string, string> tickerToSector)
    {
        _sectors = sectors;
        _tickerToSector = tickerToSector;
        foreach (var sec in sectors.Keys)
            _history[sec] = new List<(DateTimeOffset, float)>();
    }

    private static Regex? CompileTerms(List<string>? terms)
    {
        if (terms is null || terms.Count == 0)
            return null;
        var cleaned = terms
            .Select(t => Regex.Escape(TurkishText.ToLowerTr((t ?? string.Empty).Trim())))
            .Where(t => t.Length > 0)
            .ToArray();
        if (cleaned.Length == 0)
            return null;
        return new Regex(string.Join("|", cleaned), RegexOptions.Compiled);
    }

    public static SectorRouter LoadFromYaml(string yamlPath)
    {
        var sectors = new Dictionary<string, SectorSpec>(StringComparer.Ordinal);
        var tickerToSector = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);

        if (!File.Exists(yamlPath))
            return new SectorRouter(sectors, tickerToSector);

        var deserializer = new DeserializerBuilder()
            .WithNamingConvention(UnderscoredNamingConvention.Instance)
            .IgnoreUnmatchedProperties()
            .Build();

        var root = deserializer.Deserialize<SectorYamlRoot>(File.ReadAllText(yamlPath));
        if (root?.Sectors is not null)
        {
            foreach (var (secName, rawSpec) in root.Sectors)
            {
                if (rawSpec?.Keywords is null || rawSpec.Keywords.Count == 0)
                    continue;
                var kwRe = CompileTerms(rawSpec.Keywords);
                if (kwRe is null)
                    continue;

                var tickers = (rawSpec.Tickers ?? [])
                    .Select(t => (t ?? string.Empty).Trim().ToUpperInvariant())
                    .Where(t => t.Length > 0)
                    .ToArray();
                var kwTerms = rawSpec.Keywords
                    .Select(k => TurkishText.ToLowerTr((k ?? string.Empty).Trim()))
                    .Where(k => k.Length > 0)
                    .ToArray();

                sectors[secName] = new SectorSpec(
                    secName,
                    tickers,
                    kwRe,
                    kwTerms,
                    CompileTerms(rawSpec.PositiveCues),
                    CompileTerms(rawSpec.NegativeCues));

                foreach (var t in tickers)
                    tickerToSector[t] = secName;
            }
        }
        return new SectorRouter(sectors, tickerToSector);
    }

    public IReadOnlyList<SectorHit> ScoreMacroNews(string? title, string? body = "", float zsFinDiff = 0f)
    {
        string bodySlice = body is { Length: > 1200 } ? body[..1200] : (body ?? string.Empty);
        string text = TurkishText.ToLowerTr($"{title ?? string.Empty}\n{bodySlice}");
        double baseSent = float.IsFinite(zsFinDiff) ? zsFinDiff : 0.0;

        var hits = new List<SectorHit>();
        foreach (var (secName, spec) in _sectors)
        {
            var kwMatches = spec.KwRegex.Matches(text);
            if (kwMatches.Count == 0)
                continue;

            var uniqTerms = new SortedSet<string>(StringComparer.Ordinal);
            foreach (Match m in kwMatches)
                uniqTerms.Add(m.Value);

            int posHits = spec.PosRegex is not null ? spec.PosRegex.Matches(text).Count : 0;
            int negHits = spec.NegRegex is not null ? spec.NegRegex.Matches(text).Count : 0;

            double cueDelta = 0.0;
            if (posHits > 0 || negHits > 0)
                cueDelta = Math.Clamp((posHits - negHits) * 0.5, -1.5, 1.5);

            double directionScore = cueDelta != 0.0
                ? Math.Clamp(cueDelta + 0.5 * baseSent, -2.0, 2.0)
                : Math.Clamp(baseSent * 2.0, -2.0, 2.0);

            double focusMult = Math.Min(1.5, 0.8 + 0.25 * uniqTerms.Count);
            double shockScore = Math.Clamp(directionScore * focusMult, -2.5, 2.5);

            hits.Add(new SectorHit(
                secName,
                spec.Tickers,
                (float)directionScore,
                (float)shockScore,
                uniqTerms.Take(5).ToArray()));
        }
        return hits;
    }

    public IReadOnlyList<SectorHit> RecordMacroNews(DateTimeOffset publishedAtUtc, string? title, string? body = "", float zsFinDiff = 0f)
    {
        var hits = ScoreMacroNews(title, body, zsFinDiff);
        if (hits.Count == 0)
            return hits;

        var cutoff30d = publishedAtUtc.AddDays(-31);
        lock (_gate)
        {
            foreach (var h in hits)
            {
                if (!_history.TryGetValue(h.Sector, out var list))
                    continue;
                // Match build_sector_context_grid binary cue polarity weighting for rolling context
                list.Add((publishedAtUtc, h.DirectionScore));
                if (list.Count > 10_000 || (list.Count > 0 && list[0].TsUtc < cutoff30d))
                    list.RemoveAll(e => e.TsUtc < cutoff30d);
            }
        }
        return hits;
    }

    public SectorContextSnapshot GetSectorContext(string ticker, DateTimeOffset asOfUtc, int windowMinutes = 240)
    {
        if (!_tickerToSector.TryGetValue(ticker.Trim().ToUpperInvariant(), out var secName))
            return new SectorContextSnapshot("UNKNOWN", 0f, 0f, 0f);

        var cutoffW = asOfUtc.AddMinutes(-windowMinutes);
        var cutoff1h = asOfUtc.AddMinutes(-60);
        var cutoff30d = asOfUtc.AddDays(-30);

        lock (_gate)
        {
            if (!_history.TryGetValue(secName, out var list) || list.Count == 0)
                return new SectorContextSnapshot(secName, 0f, 0f, 0f);

            int cntW = 0;
            double sumSent = 0.0;
            double maxPos = 0.0;
            double minNeg = 0.0;
            int cnt1h = 0;
            int cnt30d = 0;

            foreach (var (ts, sent) in list)
            {
                if (ts > asOfUtc)
                    continue;
                if (ts >= cutoff30d)
                    cnt30d++;
                if (ts >= cutoff1h)
                    cnt1h++;
                if (ts >= cutoffW)
                {
                    cntW++;
                    sumSent += sent;
                    if (sent > maxPos) maxPos = sent;
                    if (sent < minNeg) minNeg = sent;
                }
            }

            float meanSent = cntW > 0 ? (float)(sumSent / cntW) : 0f;
            float shock = (float)(Math.Abs(maxPos) >= Math.Abs(minNeg) ? maxPos : minNeg);

            // Causal Poisson approximation for rolling 30d z-score when hourly history warms up
            float volZ = 0f;
            if (cnt30d >= 24)
            {
                double lambda = cnt30d / (30.0 * 24.0);
                double std = Math.Sqrt(Math.Max(lambda, 0.25));
                volZ = (float)Math.Clamp((cnt1h - lambda) / std, -5.0, 10.0);
            }
            return new SectorContextSnapshot(secName, meanSent, shock, volZ);
        }
    }

    private sealed class SectorYamlRoot
    {
        public Dictionary<string, SectorYamlSpec>? Sectors { get; set; }
    }

    private sealed class SectorYamlSpec
    {
        public List<string>? Tickers { get; set; }
        public List<string>? Keywords { get; set; }
        public List<string>? PositiveCues { get; set; }
        public List<string>? NegativeCues { get; set; }
    }
}
