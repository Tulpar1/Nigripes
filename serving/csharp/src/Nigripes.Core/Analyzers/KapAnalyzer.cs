using System.Text.RegularExpressions;

namespace Nigripes.Core.Analyzers;

public sealed record KapAnalysisResult(
    float IsOfficial,
    string EventType,
    float BedelsizPct,
    float BedelliPct,
    float TerpFactor,
    float SpkStage,
    float ContractRevPct,
    float ContractValueTl,
    float DividendSignal,
    float BuybackSignal,
    float EventPolarity,
    float SignalScore,
    float EventStrength);

/// <summary>
/// Deterministic 1:1 C# port of pipeline/kap_analyzer.py.
/// Verified against Python golden_deterministic.json in KapAnalyzerParityTests.
/// </summary>
public static class KapAnalyzer
{
    private static readonly Regex PctAfterRe = new(@"(?:%|yüzde\s*)(\d{1,4}(?:[.,]\d{1,2})?)", RegexOptions.Compiled);
    private static readonly Regex BedelsizPctRe = new(
        @"(?:bedelsiz|iç kaynaklardan|k[aâ]r payından bedelsiz)[^.;\n]{0,80}?(?:%|yüzde\s*)(\d{1,4}(?:[.,]\d{1,2})?)|(?:%|yüzde\s*)(\d{1,4}(?:[.,]\d{1,2})?)\s*(?:oranında\s+)?bedelsiz",
        RegexOptions.Compiled);
    private static readonly Regex BedelliPctRe = new(
        @"(?:bedelli|nakden|rüçhan hakkı)[^.;\n]{0,80}?(?:%|yüzde\s*)(\d{1,4}(?:[.,]\d{1,2})?)|(?:%|yüzde\s*)(\d{1,4}(?:[.,]\d{1,2})?)\s*(?:oranında\s+)?bedelli",
        RegexOptions.Compiled);
    private static readonly Regex ContractRevPctRe = new(
        @"(?:hasılat[aı]|ciro(?:ya|suna)|brüt satış(?:lara|larına)|gelir(?:e|ine))[^.;\n]{0,60}?(?:%|yüzde\s*)(\d{1,3}(?:[.,]\d{1,2})?)|(?:%|yüzde\s*)(\d{1,3}(?:[.,]\d{1,2})?)[^.;\n]{0,40}?(?:hasılat|ciro|brüt satış)",
        RegexOptions.Compiled);
    private static readonly Regex FxContractRe = new(
        @"(\d{1,4}(?:[.,]\d{1,3})?)\s*(milyon|mn|milyar|bn)\s*(abd doları|usd|dolar|eur|euro|avro|tl|try|türk lirası)",
        RegexOptions.Compiled);

    private static readonly Dictionary<string, double> CurrencyTlMult = new(StringComparer.Ordinal)
    {
        ["abd doları"] = 35.0,
        ["usd"] = 35.0,
        ["dolar"] = 35.0,
        ["eur"] = 38.0,
        ["euro"] = 38.0,
        ["avro"] = 38.0,
        ["tl"] = 1.0,
        ["try"] = 1.0,
        ["türk lirası"] = 1.0,
    };

    private static readonly string[] SpkApprovedKw =
        ["spk tarafından onay", "kurul tarafından onay", "onaylanm", "hak kullanım tarihi", "bülteninde yayımlan"];
    private static readonly string[] SpkAppliedKw =
        ["spk'ya başvuru", "spk başvur", "kurula başvur", "başvuru yapılmış"];
    private static readonly string[] SpkBoardKw =
        ["yönetim kurulu karar", "karar verilmiş"];
    private static readonly string[] CancelledKw =
        ["sözleşme fesih", "sözleşmenin feshi", "iptal edilmiş", "ihale iptal", "olumsuz sonuçlan"];
    private static readonly string[] NoDivKw =
        ["dağıtılmamasına", "dağıtılmayacak", "dağıtım yapılmayacak", "kar payı dağıtılmaması", "kâr payı dağıtılmaması"];
    private static readonly string[] BuybackProgramKw =
        ["geri alım programı", "programının başlatıl", "geri alım başlatıl"];
    private static readonly string[] IncentiveKw =
        ["yatırım teşvik belgesi", "kapasite artışı", "yeni fabrika", "teşvik belgesi alın"];
    private static readonly string[] NegativeShockKw =
        ["idari para cezası", "rekabet kurumu soruşturma", "üretim durdur", "faaliyet durdur", "konkordato", "kredi notu düşür", "spk suç duyuru"];

    public static double ComputeTerp(
        double cumPrice,
        double bedelliRatio = 0.0,
        double bedelsizRatio = 0.0,
        double rightsPrice = 1.0,
        double cashDividend = 0.0)
    {
        double p = Math.Max(cumPrice, 0.0);
        double rPaid = Math.Max(bedelliRatio, 0.0);
        double rBonus = Math.Max(bedelsizRatio, 0.0);
        double rPrice = Math.Max(rightsPrice, 0.0);
        double div = Math.Max(cashDividend, 0.0);
        double denom = 1.0 + rPaid + rBonus;
        if (denom <= 0.0)
            return p;
        return Math.Max(0.0, (p - div + rPaid * rPrice) / denom);
    }

    private static double ExtractFirstMatchFloat(Regex pattern, string text, double maxVal)
    {
        foreach (Match m in pattern.Matches(text))
        {
            for (int g = 1; g < m.Groups.Count; g++)
            {
                var grp = m.Groups[g];
                if (!grp.Success || string.IsNullOrEmpty(grp.Value))
                    continue;
                double val = TurkishText.ParseTrFloat(grp.Value);
                if (val > 0.0 && val <= maxVal)
                    return val;
            }
        }
        return 0.0;
    }

    private static double ExtractContractValueTl(string text)
    {
        double best = 0.0;
        foreach (Match m in FxContractRe.Matches(text))
        {
            double num = TurkishText.ParseTrFloat(m.Groups[1].Value);
            string scaleStr = m.Groups[2].Value.Trim();
            string ccyStr = m.Groups[3].Value.Trim();
            if (num <= 0.0)
                continue;
            double scale = (scaleStr is "milyar" or "bn") ? 1e9 : 1e6;
            double fx = CurrencyTlMult.GetValueOrDefault(ccyStr, 1.0);
            double valTl = num * scale * fx;
            if (valTl > best && valTl <= 5e12)
                best = valTl;
        }
        return best;
    }

    private static bool ContainsAny(string text, string[] keywords)
    {
        foreach (var k in keywords)
        {
            if (text.Contains(k, StringComparison.Ordinal))
                return true;
        }
        return false;
    }

    public static KapAnalysisResult Analyze(
        string? title,
        string? body = "",
        string? source = "",
        string? disclosureClass = "")
    {
        string srcL = TurkishText.ToLowerTr((source ?? string.Empty).Trim());
        string dcU = (disclosureClass ?? string.Empty).Trim().ToUpperInvariant();
        bool isOfficialBool = srcL.Contains("kap", StringComparison.Ordinal)
                              || (!string.IsNullOrEmpty(dcU) && dcU != "NON_KAP");

        if (!isOfficialBool)
        {
            return new KapAnalysisResult(0f, "NON_KAP", 0f, 0f, 1f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f);
        }

        string titleL = TurkishText.ToLowerTr(title ?? string.Empty);
        string rawBody = body ?? string.Empty;
        string bodySlice = rawBody.Length > 2500 ? rawBody[..2500] : rawBody;
        string bodyL = TurkishText.ToLowerTr(bodySlice);
        string fullL = $"{titleL}\n{bodyL}";

        string eventType = string.IsNullOrEmpty(dcU) ? "DIGER_KAP" : dcU;
        double bedelsizPct = 0.0;
        double bedelliPct = 0.0;
        double terpFactor = 1.0;
        double spkStage = 0.0;
        double contractRevPct = 0.0;
        double contractValueTl = 0.0;
        double dividendSignal = 0.0;
        double buybackSignal = 0.0;
        double eventPolarity = 0.0;
        double score = 0.0;

        // 1. Capital Increase (Bedelsiz vs Bedelli vs Tahsisli)
        bool hasCapKw = dcU == "SERMAYE"
                        || fullL.Contains("sermaye artır", StringComparison.Ordinal)
                        || fullL.Contains("bedelsiz", StringComparison.Ordinal)
                        || fullL.Contains("bedelli", StringComparison.Ordinal)
                        || fullL.Contains("rüçhan hakkı", StringComparison.Ordinal);
        if (hasCapKw)
        {
            bool isBedelsiz = fullL.Contains("bedelsiz", StringComparison.Ordinal)
                              || fullL.Contains("iç kaynaklardan", StringComparison.Ordinal);
            bool isBedelli = (fullL.Contains("bedelli", StringComparison.Ordinal) && !titleL.Contains("bedelsiz", StringComparison.Ordinal))
                             || fullL.Contains("bedelli sermaye", StringComparison.Ordinal)
                             || fullL.Contains("rüçhan hakkı kullanım", StringComparison.Ordinal)
                             || fullL.Contains("nakden artır", StringComparison.Ordinal);
            bool isTahsisli = fullL.Contains("tahsisli sermaye", StringComparison.Ordinal);

            if (isBedelsiz)
            {
                double pct = ExtractFirstMatchFloat(BedelsizPctRe, fullL, 5000.0);
                if (pct <= 0.0)
                    pct = ExtractFirstMatchFloat(PctAfterRe, titleL, 5000.0);
                bedelsizPct = pct > 0.0 ? pct / 100.0 : 0.50;
            }

            if (isBedelli)
            {
                double pct = ExtractFirstMatchFloat(BedelliPctRe, fullL, 5000.0);
                if (pct <= 0.0 && !isBedelsiz)
                    pct = ExtractFirstMatchFloat(PctAfterRe, titleL, 5000.0);
                bedelliPct = pct > 0.0 ? pct / 100.0 : 0.50;
            }

            if (ContainsAny(fullL, SpkApprovedKw))
                spkStage = 3.0;
            else if (ContainsAny(fullL, SpkAppliedKw))
                spkStage = 2.0;
            else if (ContainsAny(fullL, SpkBoardKw))
                spkStage = 1.0;

            double denom = 1.0 + bedelsizPct + bedelliPct;
            if (denom > 1.0)
                terpFactor = Math.Clamp(1.0 / denom, 0.02, 1.0);

            double stageMult = spkStage >= 3.0 ? 1.25 : (spkStage >= 2.0 ? 0.95 : 1.05);
            if (bedelsizPct > 0.0 && bedelliPct == 0.0)
            {
                eventType = "KAP_BEDELSIZ";
                score += Math.Min(2.4, 0.85 * Math.Log(1.0 + bedelsizPct * 2.0)) * stageMult;
            }
            else if (bedelliPct > 0.0 && bedelsizPct == 0.0)
            {
                eventType = "KAP_BEDELLI";
                double bedelliMult = spkStage <= 1.0 ? 1.2 : 0.85;
                score -= Math.Min(2.4, 0.90 * Math.Log(1.0 + bedelliPct * 2.0)) * bedelliMult;
            }
            else if (bedelsizPct > 0.0 && bedelliPct > 0.0)
            {
                eventType = "KAP_KARMA_SERMAYE";
                double netRatio = bedelsizPct - 1.3 * bedelliPct;
                score += Math.Clamp(0.6 * Math.CopySign(Math.Log(1.0 + Math.Abs(netRatio)), netRatio), -1.8, 1.8);
            }
            else if (isTahsisli)
            {
                eventType = "KAP_TAHSISLI";
                score -= 0.6;
            }
        }

        // 2. New Business / Contract / Tender
        bool isNewBiz = dcU == "YENI_IS"
                        || fullL.Contains("yeni iş ilişkisi", StringComparison.Ordinal)
                        || titleL.Contains("ihale", StringComparison.Ordinal)
                        || fullL.Contains("sözleşme imzalan", StringComparison.Ordinal)
                        || fullL.Contains("sipariş alın", StringComparison.Ordinal);
        if (isNewBiz)
        {
            bool isCancelled = ContainsAny(fullL, CancelledKw);
            double revPct = ExtractFirstMatchFloat(ContractRevPctRe, fullL, 500.0);
            contractRevPct = revPct > 0.0 ? revPct / 100.0 : 0.0;
            contractValueTl = ExtractContractValueTl(fullL);
            bool hasFxLarge = contractValueTl >= 5e7;

            if (isCancelled)
            {
                eventType = "KAP_IS_IPTAL";
                eventPolarity = -1.0;
                score -= 1.8;
            }
            else
            {
                eventType = "KAP_YENI_IS";
                eventPolarity = 1.0;
                if (contractRevPct > 0.0)
                    score += Math.Min(2.5, 0.75 + 1.4 * Math.Log(1.0 + contractRevPct * 5.0));
                else if (hasFxLarge)
                    score += 1.35;
                else
                    score += 0.85;
            }
        }

        // 3. Dividend
        bool isDiv = dcU == "TEMETTU"
                     || fullL.Contains("kar payı dağıtım", StringComparison.Ordinal)
                     || fullL.Contains("kâr payı dağıtım", StringComparison.Ordinal)
                     || titleL.Contains("temettü", StringComparison.Ordinal);
        if (isDiv)
        {
            if (ContainsAny(fullL, NoDivKw))
            {
                eventType = "KAP_TEMETTU_YOK";
                dividendSignal = -1.0;
                score -= 0.75;
            }
            else
            {
                eventType = "KAP_TEMETTU";
                dividendSignal = 1.0;
                score += 0.90;
            }
        }

        // 4. Share Buyback
        if (fullL.Contains("geri alım", StringComparison.Ordinal)
            || fullL.Contains("payların geri alınması", StringComparison.Ordinal))
        {
            if (ContainsAny(fullL, BuybackProgramKw))
            {
                eventType = "KAP_GERI_ALIM_PROGRAM";
                buybackSignal = 1.0;
                score += 1.25;
            }
            else
            {
                buybackSignal = 0.3;
                score += 0.25;
            }
        }

        // 5. Operational / Regulatory Shocks
        if (ContainsAny(fullL, IncentiveKw))
        {
            if (eventType is "DIGER_KAP" or "ODA_GENEL")
                eventType = "KAP_YATIRIM_TESVIK";
            eventPolarity = Math.Max(eventPolarity, 1.0);
            score += 1.15;
        }

        if (ContainsAny(fullL, NegativeShockKw))
        {
            eventType = "KAP_NEGATIF_SOK";
            eventPolarity = -1.0;
            score -= 1.75;
        }

        score = Math.Clamp(score, -3.0, 3.0);
        return new KapAnalysisResult(
            IsOfficial: 1f,
            EventType: eventType,
            BedelsizPct: (float)bedelsizPct,
            BedelliPct: (float)bedelliPct,
            TerpFactor: (float)terpFactor,
            SpkStage: (float)spkStage,
            ContractRevPct: (float)contractRevPct,
            ContractValueTl: (float)contractValueTl,
            DividendSignal: (float)dividendSignal,
            BuybackSignal: (float)buybackSignal,
            EventPolarity: (float)eventPolarity,
            SignalScore: (float)score,
            EventStrength: (float)Math.Abs(score));
    }
}
