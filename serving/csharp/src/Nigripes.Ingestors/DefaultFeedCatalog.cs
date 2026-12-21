using Nigripes.Core.Contracts;

namespace Nigripes.Ingestors;

/// <summary>
/// Preconfigured 3-layer zero-CAPTCHA news feed catalog:
///   Layer A: Official KAP JSON API
///   Layer B: Turkish Finance &amp; TR Macro RSS (BloombergHT, AA, Ekonomim, Investing TR, TCMB)
///   Layer C: Foreign / Global Macro &amp; Sector Shock RSS (CNBC, MarketWatch, Investing EN, OilPrice, Yahoo, Google News EN)
/// </summary>
public static class DefaultFeedCatalog
{
    public static IReadOnlyList<INewsSource> CreateAll(HttpClient http)
    {
        return
        [
            // Layer A — Official KAP
            new KapOfficialIngestor(http, TimeSpan.FromSeconds(25)),

            // Layer B — Turkish Finance & TR Macro
            new RssFeedIngestor(http, "bloomberght", "https://www.bloomberght.com/rss", "tr", NewsScope.TrMacro, TimeSpan.FromSeconds(45)),
            new RssFeedIngestor(http, "aa_ekonomi", "https://www.aa.com.tr/tr/rss/default?cat=ekonomi", "tr", NewsScope.TrMacro, TimeSpan.FromSeconds(60)),
            new RssFeedIngestor(http, "ekonomim", "https://www.ekonomim.com/rss", "tr", NewsScope.TrMacro, TimeSpan.FromSeconds(60)),
            new RssFeedIngestor(http, "investing_tr_stocks", "https://tr.investing.com/rss/news_25.rss", "tr", NewsScope.TrMacro, TimeSpan.FromSeconds(60)),
            new RssFeedIngestor(http, "investing_tr_economy", "https://tr.investing.com/rss/news_14.rss", "tr", NewsScope.TrMacro, TimeSpan.FromSeconds(60)),
            new RssFeedIngestor(http, "tcmb_gnews_tr", "https://news.google.com/rss/search?q=TCMB+OR+%22Merkez+Bankas%C4%B1%22+OR+BIST100&hl=tr&gl=TR&ceid=TR:tr", "tr", NewsScope.TrMacro, TimeSpan.FromMinutes(2)),

            // Layer C — Foreign / Global Macro & Sector Shocks (#1 Intraday signal source!)
            new RssFeedIngestor(http, "cnbc_world", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100727362", "en", NewsScope.GlobalMacro, TimeSpan.FromSeconds(60)),
            new RssFeedIngestor(http, "cnbc_markets", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=20910258", "en", NewsScope.GlobalMacro, TimeSpan.FromSeconds(60)),
            new RssFeedIngestor(http, "marketwatch_top", "https://feeds.content.dowjones.io/public/rss/mw_topstories", "en", NewsScope.GlobalMacro, TimeSpan.FromSeconds(90)),
            new RssFeedIngestor(http, "investing_en_commodities", "https://www.investing.com/rss/news_11.rss", "en", NewsScope.GlobalMacro, TimeSpan.FromSeconds(60)),
            new RssFeedIngestor(http, "investing_en_economy", "https://www.investing.com/rss/news_14.rss", "en", NewsScope.GlobalMacro, TimeSpan.FromSeconds(60)),
            new RssFeedIngestor(http, "investing_en_stocks", "https://www.investing.com/rss/news_25.rss", "en", NewsScope.GlobalMacro, TimeSpan.FromSeconds(60)),
            new RssFeedIngestor(http, "oilprice", "https://oilprice.com/rss/main", "en", NewsScope.GlobalMacro, TimeSpan.FromMinutes(2)),
            new RssFeedIngestor(http, "yahoo_finance", "https://feeds.finance.yahoo.com/rss/2.0/headline?s=CL=F,TRY=X&region=US&lang=en-US", "en", NewsScope.GlobalMacro, TimeSpan.FromMinutes(2)),
            new RssFeedIngestor(http, "gnews_en_macro", "https://news.google.com/rss/search?q=Turkey+economy+OR+CBRT+OR+BIST+OR+Brent+oil+OR+EU+steel+tariff&hl=en-US&gl=US&ceid=US:en", "en", NewsScope.GlobalMacro, TimeSpan.FromMinutes(3)),
        ];
    }
}
