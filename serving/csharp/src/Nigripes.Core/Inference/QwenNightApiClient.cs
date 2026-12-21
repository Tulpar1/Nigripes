using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using Nigripes.Core.Contracts;

namespace Nigripes.Core.Inference;

/// <summary>
/// Night-only OpenAI-compatible client for Qwen/Qwen2.5-14B-Instruct (~15-25 unique ticker news/night).
/// Uses the exact Turkish _SYSTEM_PROMPT from pipeline/01b_llm_score.py for zero train/serve shift.
/// Fail-safe: never throws on API outage; returns null so Kaplan + Hard Veto keep running safely.
/// </summary>
public sealed partial class QwenNightApiClient : ILlmScorer
{
    private const string SystemPrompt =
        "Sen Borsa İstanbul (BIST) kıdemli kurumsal hisse analistisin. " +
        "Verilen hisse haberini veya KAP bildirimini kısa/orta vadeli fiyat etkisi, beklenti sürprizi ve fiyatlanmışlık açısından değerlendir. " +
        "SADECE tek satırlık geçerli JSON döndür, başka hiçbir açıklama yazma:\n" +
        "{\"dir\": <-2..2>, \"surp\": <0..3>, \"mat\": <0..3>, \"cat\": <0|1>, \"priced\": <0..2>, \"conf\": <0..3>}\n" +
        "Kurallar (tam sayı):\n" +
        "- dir: -2=çok olumsuz (zarar, ceza, iptal, borç krizi, bedelli baskısı), -1=olumsuz, 0=nötr/rutin, +1=olumlu, +2=çok olumlu (güçlü kâr, büyük ihale/yeni iş, yüksek temettü/bedelsiz, stratejik yatırım).\n" +
        "- surp: 0=rutin/beklenen, 1=hafif sürpriz, 2=önemli sürpriz, 3=büyük beklenmedik şok.\n" +
        "- mat: 0=önemsiz prosedür (genel kurul, adres, imza sirküleri, rutin pay bildirimi), 1=küçük etki, 2=orta etki, 3=hisseyi sert hareket ettirecek büyüklük.\n" +
        "- cat: 1=gerçek fiyat katalizörü (yeni iş/ihale, bilanço/finansal rapor, temettü, sermaye artırımı, satın alma, yatırım, teşvik, kredi notu, soruşturma), 0=rutin prosedür.\n" +
        "- priced: 0=tamamen yeni/fiyatlanmamış bilgi, 1=kısmen bilinen/devam haberi, 2=eski/tekrar/zaten fiyatlanmış özet.\n" +
        "- conf: 0=belirsiz, 1=düşük güven, 2=orta güven, 3=yüksek kesinlik.";

    [GeneratedRegex(@"\{[^{}]*\}", RegexOptions.Compiled)]
    private static partial Regex JsonObjectRegex();

    private readonly HttpClient _http;
    private readonly string _endpoint;
    private readonly string? _apiKey;
    private readonly int _maxBodyChars;

    public string ModelName { get; }

    public QwenNightApiClient(HttpClient http, NigripesOptions options)
    {
        _http = http;
        _endpoint = options.NightLlmEndpoint;
        _apiKey = options.NightLlmApiKey;
        ModelName = options.NightLlmModel;
        _maxBodyChars = options.NightLlmMaxBodyChars;
    }

    public async Task<LlmScoreResult?> ScoreAsync(NormalizedNewsItem item, CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(_endpoint))
            return null;

        string bodySlice = item.Body.Length > _maxBodyChars ? item.Body[.._maxBodyChars] : item.Body;
        string userPrompt = $"Kaynak: {item.Source} | Sınıf: {item.DisclosureClass}\nBaşlık: {item.Title.Trim()}\nİçerik: {bodySlice.Trim()}";

        var payload = new
        {
            model = ModelName,
            temperature = 0.0,
            max_tokens = 64,
            messages = new object[]
            {
                new { role = "system", content = SystemPrompt },
                new { role = "user", content = userPrompt },
            },
        };
        string jsonBody = JsonSerializer.Serialize(payload);

        for (int attempt = 0; attempt < 2; attempt++)
        {
            try
            {
                using var req = new HttpRequestMessage(HttpMethod.Post, _endpoint)
                {
                    Content = new StringContent(jsonBody, Encoding.UTF8, "application/json"),
                };
                if (!string.IsNullOrWhiteSpace(_apiKey))
                    req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", _apiKey);

                using var resp = await _http.SendAsync(req, ct).ConfigureAwait(false);
                if (!resp.IsSuccessStatusCode)
                {
                    if ((int)resp.StatusCode is 429 or >= 500 && attempt == 0)
                    {
                        await Task.Delay(TimeSpan.FromMilliseconds(500 + Random.Shared.Next(400)), ct).ConfigureAwait(false);
                        continue;
                    }
                    return null;
                }

                string raw = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                using var doc = JsonDocument.Parse(raw);
                string content = doc.RootElement
                    .GetProperty("choices")[0]
                    .GetProperty("message")
                    .GetProperty("content")
                    .GetString() ?? string.Empty;

                return ParseLlmJson(content, ModelName);
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                throw;
            }
            catch
            {
                if (attempt == 0)
                {
                    try { await Task.Delay(400, ct).ConfigureAwait(false); }
                    catch { return null; }
                    continue;
                }
                return null;
            }
        }
        return null;
    }

    public static LlmScoreResult? ParseLlmJson(string? text, string modelName = "Qwen/Qwen2.5-14B-Instruct")
    {
        if (string.IsNullOrWhiteSpace(text))
            return null;
        var match = JsonObjectRegex().Match(text);
        if (!match.Success)
            return null;
        try
        {
            using var doc = JsonDocument.Parse(match.Value);
            var root = doc.RootElement;
            float Read(string k, float def = 0f) =>
                root.TryGetProperty(k, out var el) && el.TryGetSingle(out var v) ? v : def;

            float dir = Math.Clamp(Read("dir"), -2f, 2f);
            float surp = Math.Clamp(Read("surp"), 0f, 3f);
            float mat = Math.Clamp(Read("mat"), 0f, 3f);
            float cat = Read("cat") >= 0.5f ? 1f : 0f;
            float priced = Math.Clamp(Read("priced"), 0f, 2f);
            float conf = Math.Clamp(Read("conf", 1f), 0f, 3f);
            return new LlmScoreResult(dir, surp, mat, cat, priced, conf, modelName);
        }
        catch
        {
            return null;
        }
    }
}
