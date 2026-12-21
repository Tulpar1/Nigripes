using System.Text.RegularExpressions;
using YamlDotNet.Serialization;
using YamlDotNet.Serialization.NamingConventions;

namespace Nigripes.Core.Analyzers;

/// <summary>
/// Extracts BIST100 tickers from Turkish & English news using explicit ticker symbols (e.g. THYAO)
/// and folded company name aliases from config/bist_ticker_aliases.yaml.
/// </summary>
public sealed class BistTickerMatcher
{
    private readonly List<(string Ticker, Regex Pattern)> _patterns;
    private readonly HashSet<string> _knownTickers;

    public int TickerCount => _knownTickers.Count;

    public BistTickerMatcher(Dictionary<string, List<string>> aliases)
    {
        _patterns = new List<(string, Regex)>();
        _knownTickers = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (var (rawTicker, names) in aliases)
        {
            if (string.IsNullOrWhiteSpace(rawTicker))
                continue;

            var ticker = rawTicker.Trim().ToUpperInvariant();
            _knownTickers.Add(ticker);

            var escapedTerms = new List<string> { Regex.Escape(TurkishText.FoldTr(ticker)) };
            if (names is not null)
            {
                foreach (var n in names)
                {
                    var folded = TurkishText.FoldTr(n).Trim();
                    if (folded.Length >= 3)
                        escapedTerms.Add(Regex.Escape(folded));
                }
            }

            var joined = string.Join("|", escapedTerms.Distinct(StringComparer.Ordinal));
            var regex = new Regex($@"(?<![\p{{L}}\p{{N}}])(?:{joined})(?![\p{{L}}\p{{N}}])", RegexOptions.Compiled);
            _patterns.Add((ticker, regex));
        }
    }

    public static BistTickerMatcher LoadFromYaml(string yamlPath)
    {
        if (!File.Exists(yamlPath))
            return new BistTickerMatcher(new Dictionary<string, List<string>>());

        var deserializer = new DeserializerBuilder()
            .WithNamingConvention(UnderscoredNamingConvention.Instance)
            .IgnoreUnmatchedProperties()
            .Build();

        var root = deserializer.Deserialize<AliasesYamlRoot>(File.ReadAllText(yamlPath));
        return new BistTickerMatcher(root?.Tickers ?? new Dictionary<string, List<string>>());
    }

    public IReadOnlyList<string> ExtractTickers(
        string? title,
        string? body,
        IReadOnlyList<string>? explicitTickers = null)
    {
        var found = new SortedSet<string>(StringComparer.OrdinalIgnoreCase);
        if (explicitTickers is { Count: > 0 })
        {
            foreach (var t in explicitTickers)
            {
                var clean = t?.Trim().ToUpperInvariant();
                if (!string.IsNullOrEmpty(clean))
                    found.Add(clean);
            }
            if (found.Count > 0)
                return found.ToArray();
        }

        string bodySlice = body is { Length: > 1500 } ? body[..1500] : (body ?? string.Empty);
        string folded = TurkishText.FoldTr($"{title ?? string.Empty}\n{bodySlice}");
        foreach (var (ticker, pattern) in _patterns)
        {
            if (pattern.IsMatch(folded))
                found.Add(ticker);
        }
        return found.ToArray();
    }

    private sealed class AliasesYamlRoot
    {
        public Dictionary<string, List<string>>? Tickers { get; set; }
    }
}
