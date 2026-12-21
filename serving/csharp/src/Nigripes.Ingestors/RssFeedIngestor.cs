using System.Net;
using System.ServiceModel.Syndication;
using System.Text.RegularExpressions;
using System.Xml;
using System.Xml.Linq;
using Nigripes.Core.Contracts;

namespace Nigripes.Ingestors;

/// <summary>
/// Lightweight, resilient RSS/Atom poller supporting conditional GET (ETag / If-Modified-Since),
/// malformed XML fallback, and clean HTML tag stripping.
/// </summary>
public sealed partial class RssFeedIngestor : INewsSource
{
    [GeneratedRegex(@"<[^>]+>", RegexOptions.Compiled)]
    private static partial Regex HtmlTagRegex();

    [GeneratedRegex(@"\s+", RegexOptions.Compiled)]
    private static partial Regex WhitespaceRegex();

    private readonly HttpClient _http;
    private readonly string _url;
    private readonly string _language;
    private readonly NewsScope _defaultScope;
    private string? _etag;
    private DateTimeOffset? _lastModified;

    public string Name { get; }
    public TimeSpan PollInterval { get; }

    public RssFeedIngestor(
        HttpClient http,
        string name,
        string url,
        string language,
        NewsScope defaultScope,
        TimeSpan? pollInterval = null)
    {
        _http = http;
        Name = name;
        _url = url;
        _language = language;
        _defaultScope = defaultScope;
        PollInterval = pollInterval ?? TimeSpan.FromSeconds(60);
    }

    public async Task<IReadOnlyList<RawNewsItem>> PollAsync(CancellationToken ct)
    {
        try
        {
            using var req = new HttpRequestMessage(HttpMethod.Get, _url);
            req.Headers.TryAddWithoutValidation("User-Agent", "Mozilla/5.0 (compatible; NigripesBot/1.0; +https://github.com/Tulpar1/Nigripes)");
            if (!string.IsNullOrEmpty(_etag))
                req.Headers.TryAddWithoutValidation("If-None-Match", _etag);
            if (_lastModified.HasValue)
                req.Headers.IfModifiedSince = _lastModified.Value;

            using var resp = await _http.SendAsync(req, ct).ConfigureAwait(false);
            if (resp.StatusCode == HttpStatusCode.NotModified || !resp.IsSuccessStatusCode)
                return [];

            if (resp.Headers.ETag is not null)
                _etag = resp.Headers.ETag.Tag;
            if (resp.Content.Headers.LastModified.HasValue)
                _lastModified = resp.Content.Headers.LastModified.Value;

            string xml = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            return ParseFeedXml(xml);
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

    private List<RawNewsItem> ParseFeedXml(string xml)
    {
        var items = new List<RawNewsItem>();
        if (string.IsNullOrWhiteSpace(xml))
            return items;

        try
        {
            using var sr = new StringReader(xml);
            using var xr = XmlReader.Create(sr, new XmlReaderSettings
            {
                DtdProcessing = DtdProcessing.Ignore,
                IgnoreComments = true,
                IgnoreWhitespace = true,
            });
            var feed = SyndicationFeed.Load(xr);
            foreach (var entry in feed.Items)
            {
                string title = StripHtml(entry.Title?.Text);
                if (string.IsNullOrWhiteSpace(title))
                    continue;
                string body = StripHtml(entry.Summary?.Text);
                string? link = entry.Links.FirstOrDefault()?.Uri?.ToString();
                string? extId = string.IsNullOrWhiteSpace(entry.Id) ? null : $"{Name}:{entry.Id.Trim()}";
                DateTimeOffset pubUtc = entry.PublishDate != DateTimeOffset.MinValue
                    ? entry.PublishDate.ToUniversalTime()
                    : (entry.LastUpdatedTime != DateTimeOffset.MinValue
                        ? entry.LastUpdatedTime.ToUniversalTime()
                        : DateTimeOffset.UtcNow);

                items.Add(new RawNewsItem(
                    Source: Name,
                    Language: _language,
                    Title: title,
                    Body: body,
                    PublishedAtUtc: pubUtc,
                    Url: link,
                    ExternalId: extId,
                    ScopeHint: _defaultScope));
            }
            return items;
        }
        catch
        {
            return ParseFallbackXDocument(xml);
        }
    }

    private List<RawNewsItem> ParseFallbackXDocument(string xml)
    {
        var items = new List<RawNewsItem>();
        try
        {
            var doc = XDocument.Parse(xml);
            foreach (var el in doc.Descendants().Where(x => x.Name.LocalName is "item" or "entry"))
            {
                string title = StripHtml(el.Elements().FirstOrDefault(x => x.Name.LocalName == "title")?.Value);
                if (string.IsNullOrWhiteSpace(title))
                    continue;
                string body = StripHtml(
                    el.Elements().FirstOrDefault(x => x.Name.LocalName is "description" or "summary" or "content")?.Value);
                string? link = el.Elements().FirstOrDefault(x => x.Name.LocalName == "link")?.Value;
                if (string.IsNullOrWhiteSpace(link))
                    link = el.Elements().FirstOrDefault(x => x.Name.LocalName == "link")?.Attribute("href")?.Value;
                string? pubRaw = el.Elements().FirstOrDefault(x => x.Name.LocalName is "pubDate" or "published" or "updated")?.Value;
                var pubUtc = DateTimeOffset.TryParse(pubRaw, out var dto) ? dto.ToUniversalTime() : DateTimeOffset.UtcNow;

                items.Add(new RawNewsItem(
                    Source: Name,
                    Language: _language,
                    Title: title,
                    Body: body,
                    PublishedAtUtc: pubUtc,
                    Url: string.IsNullOrWhiteSpace(link) ? null : link.Trim(),
                    ScopeHint: _defaultScope));
            }
        }
        catch
        {
            // Swallow malformed XML gracefully
        }
        return items;
    }

    public static string StripHtml(string? raw)
    {
        if (string.IsNullOrWhiteSpace(raw))
            return string.Empty;
        string decoded = WebUtility.HtmlDecode(raw);
        string noTags = HtmlTagRegex().Replace(decoded, " ");
        return WhitespaceRegex().Replace(noTags, " ").Trim();
    }
}
