import importlib
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.config_loader import NlpConfig


def _get_embed_module():
    return importlib.import_module("pipeline.01_embed")


class _StatefulMockEncoder:
    """Deterministic mock EmbeddingBackend that tracks encoded text counts."""

    def __init__(self, dim: int = 4) -> None:
        self.dim = dim
        self.total_texts_encoded = 0
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str], batch_size: int) -> np.ndarray:
        self.calls.append(list(texts))
        self.total_texts_encoded += len(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            lower = text.lower()
            if "pos" in lower or "kar" in lower or "buyume" in lower:
                vecs[i] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif "neg" in lower or "zarar" in lower or "dusus" in lower:
                vecs[i] = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
            else:
                vecs[i] = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        return vecs


def test_build_news_text_truncates_at_1000():
    embed = _get_embed_module()

    prefix = "KAP YASAL UYARI " * 20  # 320 chars
    signal = "A" * 680  # brings total to 1000 chars
    overflow = "Z" * 250
    long_body = prefix + signal + overflow

    df = pd.DataFrame(
        {
            "news_id": ["n1", "n2", "n3", "n4"],
            "title": ["Baslik 1", "Baslik 2", None, "  "],
            "body": [long_body, None, "Sadece govde", ""],
        }
    )

    texts = embed.build_news_text(df, max_body_chars=1000)

    assert len(texts) == 4
    expected_body_0 = long_body[:1000]
    assert texts[0] == f"Baslik 1\n{expected_body_0}"
    assert len(expected_body_0) == 1000
    assert "Z" not in texts[0]
    assert texts[1] == "Baslik 2\n"
    assert texts[2] == "\nSadece govde"
    assert texts[3] == "\n"


def test_zero_shot_prototype_polarity():
    embed = _get_embed_module()

    # Deliberately unnormalized inputs to verify defensive L2-normalization
    pos_vecs = np.array([[2.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float64)
    neg_vecs = np.array([[0.0, 3.0, 0.0], [0.0, 1.0, 1.0]], dtype=np.float64)
    embeddings = np.array(
        [
            [5.0, 0.0, 0.0],  # positive-aligned
            [0.0, 4.0, 0.0],  # negative-aligned
        ],
        dtype=np.float64,
    )

    scores = embed.compute_zero_shot_prototype_scores(embeddings, pos_vecs, neg_vecs)

    assert list(scores.columns) == ["zs_fin_pos", "zs_fin_neg", "zs_fin_diff"]
    for col in scores.columns:
        assert scores[col].dtype == np.float32

    assert scores.loc[0, "zs_fin_diff"] > 0.0
    assert scores.loc[1, "zs_fin_diff"] < 0.0


def test_embed_checkpoint_resume(tmp_path: Path):
    embed = _get_embed_module()

    news_df = pd.DataFrame(
        {
            "news_id": ["n0", "n1", "n2", "n3", "n4"],
            "language": ["tr"] * 5,
            "title": [
                "pos news 0",
                "neg news 1",
                "neutral news 2",
                "pos news 3",
                "neg news 4",
            ],
            "body": ["body 0", "body 1", "body 2", "body 3", "body 4"],
        }
    )

    cfg = NlpConfig(
        batch_size=2,
        checkpoint_every_rows=2,
        max_body_chars=1000,
        pos_prototypes=["pos prototype 1", "pos prototype 2"],
        neg_prototypes=["neg prototype 1"],
    )

    # Run 1: encode all 5 rows across 3 chunks (2, 2, 1) + 3 prototypes = 8 texts
    encoder_1 = _StatefulMockEncoder()
    out_path_1 = embed.extract_embeddings_chunked(
        news_df, cfg, tmp_path, encoder=encoder_1
    )
    assert out_path_1 == tmp_path / "embeddings.parquet"
    assert out_path_1.exists()
    assert encoder_1.total_texts_encoded == 8

    chunk_dir = tmp_path / "chunks"
    assert (chunk_dir / "chunk_0000.parquet").exists()
    assert (chunk_dir / "chunk_0001.parquet").exists()
    assert (chunk_dir / "chunk_0002.parquet").exists()

    # Simulate interruption by removing the final chunk and final merged parquet
    (chunk_dir / "chunk_0002.parquet").unlink()
    out_path_1.unlink()

    # Run 2: resume must skip chunks 0 and 1, encoding ONLY 1 missing row + 3 prototypes = 4
    encoder_2 = _StatefulMockEncoder()
    out_path_2 = embed.extract_embeddings_chunked(
        news_df, cfg, tmp_path, encoder=encoder_2
    )
    assert out_path_2 == tmp_path / "embeddings.parquet"
    assert out_path_2.exists()
    assert encoder_2.total_texts_encoded == 4

    merged = pd.read_parquet(out_path_2)
    assert merged["news_id"].tolist() == ["n0", "n1", "n2", "n3", "n4"]
    assert list(merged.columns) == [
        "news_id",
        "embedding",
        "zs_fin_pos",
        "zs_fin_neg",
        "zs_fin_diff",
    ]
    assert merged["zs_fin_pos"].dtype == np.float32
    assert merged["zs_fin_neg"].dtype == np.float32
    assert merged["zs_fin_diff"].dtype == np.float32
    assert len(merged["embedding"].iloc[0]) == 4
