using System.Text.Json.Serialization;

namespace Nigripes.Core.Inference;

public sealed class ModelBundleConfig
{
    [JsonPropertyName("embed_model")]
    public string EmbedModel { get; set; } = "BAAI/bge-m3";

    [JsonPropertyName("classes")]
    public List<int> Classes { get; set; } = [-1, 0, 1];

    [JsonPropertyName("feature_names")]
    public List<string> FeatureNames { get; set; } = [];

    [JsonPropertyName("num_features")]
    public int NumFeatures { get; set; }

    [JsonPropertyName("one_hot_vocab")]
    public Dictionary<string, List<string>> OneHotVocab { get; set; } = new();

    [JsonPropertyName("platt_input_space")]
    public string PlattInputSpace { get; set; } = "logit";

    [JsonPropertyName("platt_a")]
    public List<double> PlattA { get; set; } = [-1.0, -1.0, -1.0];

    [JsonPropertyName("platt_b")]
    public List<double> PlattB { get; set; } = [0.0, 0.0, 0.0];

    [JsonPropertyName("onnx_models")]
    public List<string> OnnxModels { get; set; } = [];

    [JsonPropertyName("has_neural_mlp")]
    public bool HasNeuralMlp { get; set; }

    [JsonPropertyName("thresholds")]
    public Dictionary<string, double> Thresholds { get; set; } = new();

    [JsonPropertyName("pos_proto_vec")]
    public List<float> PosProtoVec { get; set; } = [];

    [JsonPropertyName("neg_proto_vec")]
    public List<float> NegProtoVec { get; set; } = [];

    [JsonPropertyName("pca_mean")]
    public List<float> PcaMean { get; set; } = [];

    [JsonPropertyName("pca_components")]
    public List<List<float>> PcaComponents { get; set; } = [];

    [JsonPropertyName("logreg_classes")]
    public List<int> LogregClasses { get; set; } = [];

    [JsonPropertyName("logreg_coef")]
    public List<List<float>> LogregCoef { get; set; } = [];

    [JsonPropertyName("logreg_intercept")]
    public List<float> LogregIntercept { get; set; } = [];

    public float GetThreshold(string key, float defaultValue)
    {
        return Thresholds.TryGetValue(key, out var val) && double.IsFinite(val)
            ? (float)val
            : defaultValue;
    }
}

public sealed record EnsemblePrediction(
    float PDown,
    float PNeutral,
    float PUp,
    float PUpStd);
