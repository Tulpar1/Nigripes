namespace Nigripes.Core.Contracts;

public sealed class NigripesOptions
{
    public string ConfigDir { get; set; } = "config";
    public string ModelsDir { get; set; } = "serving/models";
    public string SqlitePath { get; set; } = "nigripes_state.sqlite";

    // Routing times in Istanbul local time (TRT, UTC+3)
    public string TimeZoneId { get; set; } = "Europe/Istanbul";
    public TimeOnly IntradayStart { get; set; } = new(10, 5);
    public TimeOnly IntradayEnd { get; set; } = new(17, 30);

    // 4-Stage Pre-LLM Deduplication & Noise Filter
    public int ExactDedupWindowHours { get; set; } = 48;
    public int DedupWindowHours { get; set; } = 24;
    public double LexicalJaccardThreshold { get; set; } = 0.70;
    public float CosineDedupThreshold { get; set; } = 0.85f;
    public bool PreserveKapSource { get; set; } = true;
    public int MaxTickersPerEvent { get; set; } = 3;

    // Night-only Qwen2.5-14B API (18:10-09:55 TRT; never called intraday)
    public bool EnableNightLlmApi { get; set; } = false;
    public string NightLlmEndpoint { get; set; } = "https://api.deepinfra.com/v1/openai/chat/completions";
    public string NightLlmModel { get; set; } = "Qwen/Qwen2.5-14B-Instruct";
    public string? NightLlmApiKey { get; set; }
    public int NightLlmTimeoutSeconds { get; set; } = 15;
    public int NightLlmMaxBodyChars { get; set; } = 900;

    // Safety & Resource Limits (tuned for 1 OCPU ARM, 8-10 GB RAM)
    public int QueueCapacity { get; set; } = 200;
    public int OnnxIntraOpNumThreads { get; set; } = 1;
    public int OnnxInterOpNumThreads { get; set; } = 1;
    public bool ShadowOvernightSc5 { get; set; } = true;
    public int MaxBodyCharsForEmbed { get; set; } = 1000;

    public TimeZoneInfo ResolveTimeZone()
    {
        try
        {
            return TimeZoneInfo.FindSystemTimeZoneById(TimeZoneId);
        }
        catch (TimeZoneNotFoundException)
        {
            return TimeZoneInfo.FindSystemTimeZoneById("Turkey Standard Time");
        }
    }
}
