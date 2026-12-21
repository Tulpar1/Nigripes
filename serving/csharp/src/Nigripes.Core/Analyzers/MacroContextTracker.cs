using Nigripes.Core.Contracts;

namespace Nigripes.Core.Analyzers;

/// <summary>
/// Thread-safe causal rolling 60m & 240m sentiment/shock tracker for TR and Global macro news.
/// </summary>
public sealed class MacroContextTracker
{
    private readonly List<(DateTimeOffset TsUtc, float Sent)> _tr = [];
    private readonly List<(DateTimeOffset TsUtc, float Sent)> _global = [];
    private readonly Lock _gate = new();

    public void Record(NewsScope scope, DateTimeOffset publishedAtUtc, float zsFinDiff)
    {
        if (scope == NewsScope.Ticker)
            return;

        float sent = float.IsFinite(zsFinDiff) ? Math.Clamp(zsFinDiff, -2f, 2f) : 0f;
        var cutoff = publishedAtUtc.AddHours(-6);

        lock (_gate)
        {
            var list = scope == NewsScope.TrMacro ? _tr : _global;
            list.Add((publishedAtUtc, sent));
            if (list.Count > 5_000 || (list.Count > 0 && list[0].TsUtc < cutoff))
                list.RemoveAll(e => e.TsUtc < cutoff);
        }
    }

    public MacroContextSnapshot GetSnapshot(DateTimeOffset asOfUtc)
    {
        lock (_gate)
        {
            var (trS60, trK60) = Aggregate(_tr, asOfUtc, 60);
            var (trS240, trK240) = Aggregate(_tr, asOfUtc, 240);
            var (glS60, glK60) = Aggregate(_global, asOfUtc, 60);
            var (glS240, glK240) = Aggregate(_global, asOfUtc, 240);
            return new MacroContextSnapshot(trS60, trK60, trS240, trK240, glS60, glK60, glS240, glK240);
        }
    }

    private static (float Mean, float Shock) Aggregate(
        List<(DateTimeOffset TsUtc, float Sent)> list,
        DateTimeOffset asOfUtc,
        int minutes)
    {
        var cutoff = asOfUtc.AddMinutes(-minutes);
        int cnt = 0;
        double sum = 0.0;
        double maxPos = 0.0;
        double minNeg = 0.0;

        foreach (var (ts, sent) in list)
        {
            if (ts > asOfUtc || ts < cutoff)
                continue;
            cnt++;
            sum += sent;
            if (sent > maxPos) maxPos = sent;
            if (sent < minNeg) minNeg = sent;
        }

        float mean = cnt > 0 ? (float)(sum / cnt) : 0f;
        float shock = (float)(Math.Abs(maxPos) >= Math.Abs(minNeg) ? maxPos : minNeg);
        return (mean, shock);
    }
}
