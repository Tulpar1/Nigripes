using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace Nigripes.Core.Analyzers;

/// <summary>
/// Character-for-character parity with Python's _TR_LOWER_MAP (kap_analyzer.py / sector_router.py)
/// and _TR_FOLD_MAP (00_normalize.py). Never rely on OS locale ToLower().
/// </summary>
public static partial class TurkishText
{
    public static string ToLowerTr(string? input)
    {
        if (string.IsNullOrEmpty(input))
            return string.Empty;

        var sb = new StringBuilder(input.Length);
        foreach (var ch in input)
        {
            sb.Append(ch switch
            {
                'İ' => 'i',
                'I' => 'ı',
                'Ğ' => 'ğ',
                'Ü' => 'ü',
                'Ş' => 'ş',
                'Ö' => 'ö',
                'Ç' => 'ç',
                >= 'A' and <= 'Z' => (char)(ch + 32),
                _ => ch,
            });
        }
        return sb.ToString();
    }

    public static string FoldTr(string? input)
    {
        if (string.IsNullOrEmpty(input))
            return string.Empty;

        var sb = new StringBuilder(input.Length);
        foreach (var ch in input)
        {
            sb.Append(ch switch
            {
                'İ' or 'I' or 'ı' => 'i',
                'Ş' or 'ş' => 's',
                'Ğ' or 'ğ' => 'g',
                'Ü' or 'ü' => 'u',
                'Ö' or 'ö' => 'o',
                'Ç' or 'ç' => 'c',
                'â' or 'Â' => 'a',
                'î' or 'Î' => 'i',
                'û' or 'Û' => 'u',
                >= 'A' and <= 'Z' => (char)(ch + 32),
                _ => char.ToLowerInvariant(ch),
            });
        }
        return sb.ToString();
    }

    public static double ParseTrFloat(string? numStr)
    {
        if (string.IsNullOrWhiteSpace(numStr))
            return 0.0;

        var s = numStr.Trim();
        if (s.Contains(',') && s.Contains('.'))
        {
            // 1.250,50 -> 1250.50
            s = s.Replace(".", string.Empty, StringComparison.Ordinal)
                 .Replace(",", ".", StringComparison.Ordinal);
        }
        else if (s.Contains(','))
        {
            s = s.Replace(",", ".", StringComparison.Ordinal);
        }

        return double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out var val)
               && double.IsFinite(val)
            ? val
            : 0.0;
    }

    private static readonly (string Name, Regex Pattern)[] KapClassPatterns =
    [
        ("FINANSAL_RAPOR", new Regex(@"\b(finansal rapor\w*|finansal tablo\w*|bilanco\w*|kar zarar|faaliyet rapor\w*|mali tablo\w*|bagimsiz denetim\w*)\b", RegexOptions.Compiled)),
        ("YENI_IS", new Regex(@"\b(yeni is iliskisi|is iliskisi|ihale\w*|sozlesme\w*|siparis\w*|anlasma\w*)\b", RegexOptions.Compiled)),
        ("TEMETTU", new Regex(@"\b(temettu\w*|kar payi\w*)\b", RegexOptions.Compiled)),
        ("SERMAYE", new Regex(@"\b(sermaye artir\w*|sermaye azalt\w*|bedelli\w*|bedelsiz\w*|kayitli sermaye)\b", RegexOptions.Compiled)),
        ("ODA_GENEL", new Regex(@"\b(ozel durum aciklamas\w*|genel kurul\w*)\b", RegexOptions.Compiled)),
    ];

    public static string DeriveKapDisclosureClass(string? title, string? source)
    {
        if (string.IsNullOrWhiteSpace(source) || !source.Trim().Equals("kap", StringComparison.OrdinalIgnoreCase))
            return "NON_KAP";

        var folded = FoldTr(title);
        foreach (var (name, pattern) in KapClassPatterns)
        {
            if (pattern.IsMatch(folded))
                return name;
        }
        return "DIGER_KAP";
    }

    public static bool IsOfficialKapSource(string? source)
    {
        if (string.IsNullOrWhiteSpace(source))
            return false;
        return source.Trim().Contains("kap", StringComparison.OrdinalIgnoreCase);
    }

    [GeneratedRegex(@"[^\p{L}\p{N}]+", RegexOptions.Compiled)]
    private static partial Regex NonAlphaNumRegex();

    private static readonly HashSet<string> StopWords = new(StringComparer.Ordinal)
    {
        "ve", "ile", "icin", "bir", "bu", "da", "de", "mi", "mu", "ne", "olan", "olarak",
        "the", "and", "for", "with", "that", "from", "into", "over", "after", "about",
        "in", "on", "at", "to", "of", "by", "is", "are", "was", "were", "as", "an", "or",
        "hakkinda", "iliskin", "son", "yeni", "ile", "dair", "aciklama", "bildirim",
    };

    public static HashSet<string> TokenizeForJaccard(string? foldedText)
    {
        var result = new HashSet<string>(StringComparer.Ordinal);
        if (string.IsNullOrWhiteSpace(foldedText))
            return result;

        var parts = NonAlphaNumRegex().Split(foldedText);
        foreach (var p in parts)
        {
            if (p.Length >= 2 && !StopWords.Contains(p))
                result.Add(p);
        }
        return result;
    }

    public static double ComputeJaccard(HashSet<string> a, HashSet<string> b)
    {
        if (a.Count == 0 || b.Count == 0)
            return 0.0;

        int inter = 0;
        var small = a.Count <= b.Count ? a : b;
        var large = a.Count <= b.Count ? b : a;
        foreach (var token in small)
        {
            if (large.Contains(token))
                inter++;
        }

        int union = a.Count + b.Count - inter;
        return union > 0 ? (double)inter / union : 0.0;
    }
}
