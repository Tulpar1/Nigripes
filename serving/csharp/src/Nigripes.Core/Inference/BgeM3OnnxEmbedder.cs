using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;
using Nigripes.Core.Contracts;
using Nigripes.Core.Filtering;

namespace Nigripes.Core.Inference;

/// <summary>
/// Local CPU-only BGE-M3 INT8 ONNX embedder tuned for 1 OCPU ARM VPS (1 intra/inter thread, ~580 MB RAM).
/// </summary>
public sealed class BgeM3OnnxEmbedder : IEmbedder
{
    public int Dimension { get; } = 1024;
    private readonly InferenceSession _session;
    private readonly SentencePieceTokenizer _tokenizer;
    private readonly float[] _posProto;
    private readonly float[] _negProto;
    private readonly int _maxSeqLen;
    private readonly Lock _gate = new();

    private BgeM3OnnxEmbedder(
        InferenceSession session,
        SentencePieceTokenizer tokenizer,
        float[] posProto,
        float[] negProto,
        int maxSeqLen)
    {
        _session = session;
        _tokenizer = tokenizer;
        _posProto = posProto;
        _negProto = negProto;
        _maxSeqLen = maxSeqLen;
    }

    public static BgeM3OnnxEmbedder Load(
        string onnxPath,
        string sentencePieceModelPath,
        IReadOnlyList<float>? posProtoVec = null,
        IReadOnlyList<float>? negProtoVec = null,
        int maxSeqLen = 512,
        int intraOpThreads = 1,
        int interOpThreads = 1)
    {
        var opts = new SessionOptions
        {
            IntraOpNumThreads = Math.Max(1, intraOpThreads),
            InterOpNumThreads = Math.Max(1, interOpThreads),
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
        };

        using var modelStream = File.OpenRead(sentencePieceModelPath);
        var tokenizer = LlamaTokenizer.Create(modelStream, addBeginOfSentence: false, addEndOfSentence: false);
        var session = new InferenceSession(onnxPath, opts);

        var pos = posProtoVec is { Count: > 0 } ? posProtoVec.ToArray() : [];
        var neg = negProtoVec is { Count: > 0 } ? negProtoVec.ToArray() : [];
        return new BgeM3OnnxEmbedder(session, tokenizer, pos, neg, maxSeqLen);
    }

    public float[] Embed(string text)
    {
        // XLM-RoBERTa / BGE-M3 uses <s>=0, </s>=2 and shifts raw SentencePiece IDs by +1 (fairseq offset)
        var rawIds = _tokenizer.EncodeToIds(text ?? string.Empty);
        int maxBody = Math.Max(1, _maxSeqLen - 2);
        int take = Math.Min(rawIds.Count, maxBody);
        int total = take + 2;

        var inputIds = new long[total];
        var attnMask = new long[total];
        inputIds[0] = 0; // <s>
        attnMask[0] = 1;
        for (int i = 0; i < take; i++)
        {
            inputIds[i + 1] = rawIds[i] + 1L;
            attnMask[i + 1] = 1;
        }
        inputIds[total - 1] = 2; // </s>
        attnMask[total - 1] = 1;

        var idTensor = new DenseTensor<long>(inputIds, [1, total]);
        var maskTensor = new DenseTensor<long>(attnMask, [1, total]);

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_ids", idTensor),
            NamedOnnxValue.CreateFromTensor("attention_mask", maskTensor),
        };

        float[] clsVec;
        lock (_gate)
        {
            using var results = _session.Run(inputs);
            var outTensor = results.First().AsTensor<float>();
            var dims = outTensor.Dimensions;
            if (dims.Length == 3)
            {
                // [batch=1, seq, hidden] -> CLS token pooling (matches BGE-M3 default)
                int hidden = dims[2];
                clsVec = new float[hidden];
                for (int h = 0; h < hidden; h++)
                    clsVec[h] = outTensor[0, 0, h];
            }
            else
            {
                clsVec = outTensor.ToArray();
            }
        }

        // L2 normalize
        double normSq = 0.0;
        for (int i = 0; i < clsVec.Length; i++)
            normSq += clsVec[i] * clsVec[i];
        float norm = (float)Math.Sqrt(normSq);
        if (norm > 1e-12f)
        {
            for (int i = 0; i < clsVec.Length; i++)
                clsVec[i] /= norm;
        }
        return clsVec;
    }

    public (float Pos, float Neg, float Diff) ComputeZeroShotFinance(float[] embedding)
    {
        if (_posProto.Length == 0 || _negProto.Length == 0)
            return (0f, 0f, 0f);
        float pos = PreLlmDedupFilter.DotProduct(embedding, _posProto);
        float neg = PreLlmDedupFilter.DotProduct(embedding, _negProto);
        return (pos, neg, pos - neg);
    }

    public void Dispose()
    {
        lock (_gate)
            _session.Dispose();
    }
}
