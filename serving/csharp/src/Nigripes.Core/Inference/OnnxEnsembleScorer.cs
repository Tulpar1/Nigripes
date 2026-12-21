using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Nigripes.Core.Contracts;

namespace Nigripes.Core.Inference;

/// <summary>
/// Loads exported ONNX ensemble members (LightGBM + CatBoost + XGBoost) and model_bundle.json,
/// builds exact float32 feature vectors (including one-hots, linear text stacker, optional PCA,
/// and LLM/KAP synergy terms), averages member probabilities, and applies exact logit-space Platt calibration.
/// </summary>
public sealed class OnnxEnsembleScorer : IDisposable
{
    public ModelBundleConfig Bundle { get; }
    private readonly List<InferenceSession> _sessions = [];
    private readonly List<string> _inputNames = [];
    private readonly Lock _gate = new();

    private OnnxEnsembleScorer(ModelBundleConfig bundle, List<InferenceSession> sessions, List<string> inputNames)
    {
        Bundle = bundle;
        _sessions = sessions;
        _inputNames = inputNames;
    }

    public static OnnxEnsembleScorer Load(string bundleDir, int intraOpThreads = 1, int interOpThreads = 1)
    {
        var jsonPath = Path.Combine(bundleDir, "model_bundle.json");
        var bundle = JsonSerializer.Deserialize<ModelBundleConfig>(File.ReadAllText(jsonPath))
                     ?? throw new InvalidOperationException($"Failed to parse {jsonPath}");

        var sessionOpts = new SessionOptions
        {
            IntraOpNumThreads = Math.Max(1, intraOpThreads),
            InterOpNumThreads = Math.Max(1, interOpThreads),
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
        };

        var modelFiles = bundle.OnnxModels.Count > 0
            ? bundle.OnnxModels
            : Directory.GetFiles(bundleDir, "*.onnx")
                .Select(Path.GetFileName)
                .Where(n => n is not null && !n.Equals("text_mlp.onnx", StringComparison.OrdinalIgnoreCase))
                .Cast<string>()
                .OrderBy(n => n, StringComparer.OrdinalIgnoreCase)
                .ToList();

        var sessions = new List<InferenceSession>();
        var inputNames = new List<string>();
        foreach (var file in modelFiles)
        {
            var fullPath = Path.Combine(bundleDir, file);
            if (!File.Exists(fullPath))
                continue;
            var sess = new InferenceSession(fullPath, sessionOpts);
            sessions.Add(sess);
            inputNames.Add(sess.InputMetadata.Keys.First());
        }

        if (sessions.Count == 0)
            throw new FileNotFoundException($"No ONNX model files found in {bundleDir}");

        return new OnnxEnsembleScorer(bundle, sessions, inputNames);
    }

    public static (float PDown, float PUp) ComputeLinearTextStacker(ModelBundleConfig bundle, float[]? embedding)
    {
        if (embedding is null || embedding.Length == 0 || bundle.LogregCoef.Count == 0 || bundle.LogregClasses.Count == 0)
            return (0f, 0f);

        int nRows = bundle.LogregCoef.Count;
        double[] probs;

        if (bundle.LogregClasses.Count == 2 && nRows == 1)
        {
            double z = bundle.LogregIntercept.Count > 0 ? bundle.LogregIntercept[0] : 0.0;
            var w = bundle.LogregCoef[0];
            int len = Math.Min(w.Count, embedding.Length);
            for (int i = 0; i < len; i++)
                z += w[i] * embedding[i];
            z = Math.Clamp(z, -60.0, 60.0);
            double p1 = 1.0 / (1.0 + Math.Exp(-z));
            probs = [1.0 - p1, p1];
        }
        else
        {
            var logits = new double[nRows];
            double maxLogit = double.NegativeInfinity;
            for (int r = 0; r < nRows; r++)
            {
                double z = r < bundle.LogregIntercept.Count ? bundle.LogregIntercept[r] : 0.0;
                var w = bundle.LogregCoef[r];
                int len = Math.Min(w.Count, embedding.Length);
                for (int i = 0; i < len; i++)
                    z += w[i] * embedding[i];
                logits[r] = z;
                if (z > maxLogit) maxLogit = z;
            }
            double sumExp = 0.0;
            probs = new double[nRows];
            for (int r = 0; r < nRows; r++)
            {
                probs[r] = Math.Exp(Math.Clamp(logits[r] - maxLogit, -60.0, 60.0));
                sumExp += probs[r];
            }
            if (sumExp > 0.0)
            {
                for (int r = 0; r < nRows; r++)
                    probs[r] /= sumExp;
            }
        }

        float pDown = 0f;
        float pUp = 0f;
        for (int i = 0; i < bundle.LogregClasses.Count && i < probs.Length; i++)
        {
            if (bundle.LogregClasses[i] == -1) pDown = (float)probs[i];
            if (bundle.LogregClasses[i] == 1) pUp = (float)probs[i];
        }
        return (pDown, pUp);
    }

    public static float[] ApplyLogitPlattScaling(
        double[] rawAligned3,
        IReadOnlyList<double> plattA,
        IReadOnlyList<double> plattB)
    {
        var cal = new double[3];
        double sum = 0.0;
        for (int c = 0; c < 3; c++)
        {
            double pClip = Math.Clamp(rawAligned3[c], 1e-6, 1.0 - 1e-6);
            double logit = Math.Log(pClip / (1.0 - pClip));
            double a = c < plattA.Count ? plattA[c] : -1.0;
            double b = c < plattB.Count ? plattB[c] : 0.0;
            double z = Math.Clamp(a * logit + b, -60.0, 60.0);
            cal[c] = 1.0 / (1.0 + Math.Exp(z));
            sum += cal[c];
        }
        if (sum <= 0.0)
            return [1f / 3f, 1f / 3f, 1f / 3f];
        return [(float)(cal[0] / sum), (float)(cal[1] / sum), (float)(cal[2] / sum)];
    }

    public float[] BuildFeatureVector(Dictionary<string, float> featureValues, Dictionary<string, string>? categoricals = null, float[]? embedding = null)
    {
        var names = Bundle.FeatureNames;
        var vec = new float[names.Count];

        var (textPDown, textPUp) = ComputeLinearTextStacker(Bundle, embedding);
        float[]? pcaVals = ComputePca(Bundle, embedding);

        for (int i = 0; i < names.Count; i++)
        {
            string fn = names[i];
            if (fn == "text_p_down")
            {
                vec[i] = textPDown;
            }
            else if (fn == "text_p_up")
            {
                vec[i] = textPUp;
            }
            else if (fn.StartsWith("pca_", StringComparison.Ordinal) && pcaVals is not null
                     && int.TryParse(fn.AsSpan(4), out int pIdx) && pIdx >= 0 && pIdx < pcaVals.Length)
            {
                vec[i] = pcaVals[pIdx];
            }
            else if (fn.StartsWith("oh_", StringComparison.Ordinal) && categoricals is not null)
            {
                vec[i] = EvalOneHot(fn, categoricals);
            }
            else if (featureValues.TryGetValue(fn, out var fv))
            {
                vec[i] = fv;
            }
            else
            {
                vec[i] = 0f;
            }
        }
        return vec;
    }

    private float EvalOneHot(string ohName, Dictionary<string, string> categoricals)
    {
        foreach (var (col, vocab) in Bundle.OneHotVocab)
        {
            string prefix = $"oh_{col}_";
            if (!ohName.StartsWith(prefix, StringComparison.Ordinal))
                continue;
            string targetCat = ohName[prefix.Length..];
            string actual = categoricals.TryGetValue(col, out var av) && !string.IsNullOrEmpty(av)
                ? av
                : "__MISSING__";
            if (targetCat == "__OTHER__")
                return vocab.Contains(actual, StringComparer.Ordinal) ? 0f : 1f;
            return string.Equals(actual, targetCat, StringComparison.Ordinal) ? 1f : 0f;
        }
        return 0f;
    }

    private static float[]? ComputePca(ModelBundleConfig bundle, float[]? embedding)
    {
        if (embedding is null || bundle.PcaComponents.Count == 0)
            return null;
        int nComp = bundle.PcaComponents.Count;
        var outVec = new float[nComp];
        for (int k = 0; k < nComp; k++)
        {
            var comp = bundle.PcaComponents[k];
            double dot = 0.0;
            int len = Math.Min(comp.Count, embedding.Length);
            for (int j = 0; j < len; j++)
            {
                double mean = j < bundle.PcaMean.Count ? bundle.PcaMean[j] : 0.0;
                dot += (embedding[j] - mean) * comp[j];
            }
            outVec[k] = (float)dot;
        }
        return outVec;
    }

    public EnsemblePrediction Predict(
        Dictionary<string, float> featureValues,
        Dictionary<string, string>? categoricals = null,
        float[]? embedding = null)
    {
        var vec = BuildFeatureVector(featureValues, categoricals, embedding);
        var tensor = new DenseTensor<float>(vec, [1, vec.Length]);

        double sumDown = 0.0, sumNeu = 0.0, sumUp = 0.0;
        var memberUps = new List<double>(_sessions.Count);

        lock (_gate)
        {
            for (int s = 0; s < _sessions.Count; s++)
            {
                var inputs = new List<NamedOnnxValue>(1)
                {
                    NamedOnnxValue.CreateFromTensor(_inputNames[s], tensor),
                };
                using var results = _sessions[s].Run(inputs);
                var aligned = ExtractAlignedProbs(results);
                sumDown += aligned[0];
                sumNeu += aligned[1];
                sumUp += aligned[2];
                memberUps.Add(aligned[2]);
            }
        }

        double n = Math.Max(1, _sessions.Count);
        var avg = new[] { sumDown / n, sumNeu / n, sumUp / n };
        double rowSum = avg[0] + avg[1] + avg[2];
        if (rowSum > 0.0)
        {
            avg[0] /= rowSum;
            avg[1] /= rowSum;
            avg[2] /= rowSum;
        }

        float pUpStd = 0f;
        if (memberUps.Count >= 2)
        {
            double meanUp = avg[2];
            double varUp = memberUps.Sum(u => (u - meanUp) * (u - meanUp)) / memberUps.Count;
            pUpStd = (float)Math.Sqrt(varUp);
        }

        var cal = ApplyLogitPlattScaling(avg, Bundle.PlattA, Bundle.PlattB);
        return new EnsemblePrediction(cal[0], cal[1], cal[2], pUpStd);
    }

    private static double[] ExtractAlignedProbs(IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results)
    {
        // Locate probability tensor (typically second output when first is int64 label)
        foreach (var r in results)
        {
            if (r.Value is Tensor<float> t && t.Length >= 2)
            {
                var flat = t.ToArray();
                if (flat.Length == 2)
                    return [0.0, flat[0], flat[1]]; // binary_up_target: [not_up, up] -> [-1: 0, 0: p0, 1: p1]
                if (flat.Length >= 3)
                    return [flat[0], flat[1], flat[2]];
            }
        }
        return [0.0, 0.5, 0.5];
    }

    public void Dispose()
    {
        lock (_gate)
        {
            foreach (var s in _sessions)
                s.Dispose();
            _sessions.Clear();
        }
    }
}
