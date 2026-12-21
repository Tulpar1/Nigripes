using YamlDotNet.Serialization;
using YamlDotNet.Serialization.NamingConventions;

namespace Nigripes.Core.Analyzers;

public sealed record TickerFundamentals(double MarketCapTl, double FreeFloatPct);

public sealed record FundamentalFeatures(
    float LogMcap,
    float FreeFloatPct,
    float ContractToMcap,
    float FloatAdjScore);

public sealed class FundamentalsStore
{
    private const double DefaultMcapTl = 20_000_000_000.0;
    private const double DefaultFreeFloat = 0.30;
    private readonly Dictionary<string, TickerFundamentals> _map;

    public int Count => _map.Count;

    public FundamentalsStore(Dictionary<string, TickerFundamentals>? map = null)
    {
        _map = map ?? new Dictionary<string, TickerFundamentals>(StringComparer.OrdinalIgnoreCase);
    }

    public static FundamentalsStore LoadFromYaml(string yamlPath)
    {
        if (!File.Exists(yamlPath))
            return new FundamentalsStore();

        var deserializer = new DeserializerBuilder()
            .WithNamingConvention(UnderscoredNamingConvention.Instance)
            .IgnoreUnmatchedProperties()
            .Build();

        var root = deserializer.Deserialize<FundamentalsYamlRoot>(File.ReadAllText(yamlPath));
        var map = new Dictionary<string, TickerFundamentals>(StringComparer.OrdinalIgnoreCase);
        if (root?.Fundamentals is not null)
        {
            foreach (var (ticker, entry) in root.Fundamentals)
            {
                if (string.IsNullOrWhiteSpace(ticker))
                    continue;
                map[ticker.Trim().ToUpperInvariant()] = new TickerFundamentals(
                    entry.MarketCapTl > 0 ? entry.MarketCapTl : DefaultMcapTl,
                    entry.FreeFloatPct > 0 ? entry.FreeFloatPct : DefaultFreeFloat);
            }
        }
        return new FundamentalsStore(map);
    }

    public TickerFundamentals Get(string ticker)
    {
        return _map.TryGetValue(ticker.Trim().ToUpperInvariant(), out var f)
            ? f
            : new TickerFundamentals(DefaultMcapTl, DefaultFreeFloat);
    }

    public FundamentalFeatures ComputeFeatures(string ticker, float contractValueTl, float kapSignalScore)
    {
        var f = Get(ticker);
        double mcap = Math.Max(f.MarketCapTl, 1e6);
        double ff = Math.Clamp(f.FreeFloatPct, 0.01, 1.0);
        double logMcap = Math.Log10(mcap);
        double contractToMcap = Math.Clamp(contractValueTl / mcap, 0.0, 2.0);
        double floatAdj = kapSignalScore / Math.Sqrt(Math.Clamp(f.FreeFloatPct, 0.05, 1.0));
        return new FundamentalFeatures((float)logMcap, (float)ff, (float)contractToMcap, (float)floatAdj);
    }

    private sealed class FundamentalsYamlRoot
    {
        public Dictionary<string, FundamentalEntry>? Fundamentals { get; set; }
    }

    private sealed class FundamentalEntry
    {
        public double MarketCapTl { get; set; }
        public double FreeFloatPct { get; set; }
    }
}
