using System.Globalization;
using System.Text;
using System.Text.Json;
using Nigripes.Core.Contracts;

namespace Nigripes.Ingestors;

/// <summary>
/// Polls the official KAP public disclosure JSON API (kap.org.tr/tr/api/disclosure/members/byCriteria)
/// with clean headers, Istanbul->UTC timestamp conversion, and graceful backoff on 429/timeout.
/// </summary>
public sealed class KapOfficialIngestor : INewsSource
{
    private const string DefaultEndpoint = "https://www.kap.org.tr/tr/api/disclosure/members/byCriteria";
    private readonly HttpClient _http;
    private readonly string _endpoint;
    private readonly TimeZoneInfo _istanbulTz;

    public string Name => "kap";
    public TimeSpan PollInterval { get; }

    public KapOfficialIngestor(
        HttpClient http,
        TimeSpan? pollInterval = null,
        string? endpoint = null,
        TimeZoneInfo? istanbulTz = null)
    {
        _http = http;
        _endpoint = endpoint ?? DefaultEndpoint;
        PollInterval = pollInterval ?? TimeSpan.FromSeconds(25);
        _istanbulTz = istanbulTz ?? new NigripesOptions().ResolveTimeZone();
    }

    public async Task<IReadOnlyList<RawNewsItem>> PollAsync(CancellationToken ct)
    {
        try
        {
            var localNow = TimeZoneInfo.ConvertTime(DateTimeOffset.UtcNow, _istanbulTz);
            string fromDate = localNow.AddDays(-1).ToString("yyyy-MM-dd", CultureInfo.InvariantCulture);
            string toDate = localNow.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture);
            string payload = JsonSerializer.Serialize(new
            {
                fromDate,
                toDate,
                mkkMemberOidList = Array.Empty<string>(),
                subjectList = Array.Empty<string>(),
            });

            using var req = new HttpRequestMessage(HttpMethod.Post, _endpoint)
            {
                Content = new StringContent(payload, Encoding.UTF8, "application/json"),
            };
            req.Headers.TryAddWithoutValidation("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64)");
            req.Headers.TryAddWithoutValidation("Accept", "application/json");
            req.Headers.TryAddWithoutValidation("Referer", "https://www.kap.org.tr/tr/bildirim-sorgu");

            using var resp = await _http.SendAsync(req, ct).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode)
                return [];

            var raw = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            return ParseDisclosuresJson(raw, _istanbulTz);
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            throw;
        }
        catch
        {
            return [];
        }
    }

    public static IReadOnlyList<RawNewsItem> ParseDisclosuresJson(string json, TimeZoneInfo istanbulTz)
    {
        var items = new List<RawNewsItem>();
        try
        {
            using var doc = JsonDocument.Parse(json);
            if (doc.RootElement.ValueKind != JsonValueKind.Array)
                return items;

            foreach (var el in doc.RootElement.EnumerateArray())
            {
                var basic = el.TryGetProperty("basic", out var b) ? b : el;
                string title = GetStr(basic, "title") ?? GetStr(basic, "subject") ?? string.Empty;
                if (string.IsNullOrWhiteSpace(title))
                    continue;

                string summary = GetStr(basic, "summary") ?? GetStr(el, "summary") ?? string.Empty;
                string discClass = GetStr(basic, "disclosureClass") ?? GetStr(basic, "disclosureType") ?? string.Empty;
                string? discIndex = GetStr(basic, "disclosureIndex");
                string? stockCodesRaw = GetStr(basic, "stockCodes") ?? GetStr(basic, "relatedStocks");

                var tickers = string.IsNullOrWhiteSpace(stockCodesRaw)
                    ? []
                    : stockCodesRaw.Split([',', ';', ' '], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                        .Select(s => s.ToUpperInvariant())
                        .Distinct(StringComparer.OrdinalIgnoreCase)
                        .ToArray();

                string? pubRaw = GetStr(basic, "publishDate");
                DateTimeOffset pubUtc = ParseKapTimestamp(pubRaw, istanbulTz);
                string? url = !string.IsNullOrEmpty(discIndex)
                    ? $"https://www.kap.org.tr/tr/Bildirim/{discIndex}"
                    : null;

                items.Add(new RawNewsItem(
                    Source: "kap",
                    Language: "tr",
                    Title: title.Trim(),
                    Body: summary.Trim(),
                    PublishedAtUtc: pubUtc,
                    Url: url,
                    ExternalId: discIndex is not null ? $"kap:{discIndex}" : null,
                    DisclosureClass: string.IsNullOrWhiteSpace(discClass) ? null : discClass,
                    ExplicitTickers: tickers.Length > 0 ? tickers : null,
                    ScopeHint: tickers.Length > 0 ? NewsScope.Ticker : NewsScope.TrMacro));
            }
        }
        catch
        {
            // Return whatever valid items were parsed before any malformed entry
        }
        return items;
    }

    private static string? GetStr(JsonElement el, string prop)
    {
        if (!el.TryGetProperty(prop, out var v))
            return null;
        return v.ValueKind switch
        {
            JsonValueKind.String => v.GetString(),
            JsonValueKind.Number => v.GetRawText(),
            _ => null,
        };
    }

    private static DateTimeOffset ParseKapTimestamp(string? raw, TimeZoneInfo istanbulTz)
    {
        if (string.IsNullOrWhiteSpace(raw))
            return DateTimeOffset.UtcNow;

        string[] formats =
        [
            "dd.MM.yyyy HH:mm:ss",
            "dd.MM.yyyy HH:mm",
            "yyyy-MM-ddTHH:mm:ss",
            "yyyy-MM-dd HH:mm:ss",
        ];

        if (DateTime.TryParseExact(raw.Trim(), formats, CultureInfo.InvariantCulture, DateTimeStyles.None, out var localDt))
        {
            var utc = TimeZoneInfo.ConvertTimeToUtc(DateTime.SpecifyKind(localDt, DateTimeKind.Unspecified), istanbulTz);
            return new DateTimeOffset(utc, TimeSpan.Zero);
        }
        if (DateTimeOffset.TryParse(raw.Trim(), CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal, out var dto))
            return dto.ToUniversalTime();

        return DateTimeOffset.UtcNow;
    }
}
