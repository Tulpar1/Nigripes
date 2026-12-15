"""FP16 embedding extraction with chunked checkpoint/resume and zero-shot prototype scoring."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.config_loader import NlpConfig

_CHUNK_ARROW_SCHEMA = pa.schema(
    [
        pa.field("news_id", pa.string()),
        pa.field("embedding", pa.list_(pa.float32())),
        pa.field("zs_fin_pos", pa.float32()),
        pa.field("zs_fin_neg", pa.float32()),
        pa.field("zs_fin_diff", pa.float32()),
    ]
)


class EmbeddingBackend(Protocol):
    """Protocol for text embedding backends returning L2-normalized float32 vectors."""

    def encode(self, texts: list[str], batch_size: int) -> np.ndarray:
        """Encode texts into an L2-normalized float32 array of shape (N, D)."""
        ...


class BgeM3Backend:
    """Lazy-loading SentenceTransformer backend for BAAI/bge-m3 with CUDA FP16 autocast."""

    def __init__(self, model_name: str = "BAAI/bge-m3") -> None:
        self.model_name = model_name
        self._model = None
        self._torch = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._torch = torch
        self._model = SentenceTransformer(self.model_name, device=device)

    def encode(self, texts: list[str], batch_size: int) -> np.ndarray:
        """Encode texts using FP16 autocast on CUDA when available and return float32."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        self._ensure_loaded()
        assert self._torch is not None
        assert self._model is not None

        torch = self._torch
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.float16)
            if torch.cuda.is_available()
            else contextlib.nullcontext()
        )
        # intfloat/multilingual-e5-* models expect a "passage: " prefix for optimal embeddings
        model_inputs = (
            [t if t.startswith(("passage: ", "query: ")) else f"passage: {t}" for t in texts]
            if "e5" in self.model_name.lower()
            else texts
        )
        with torch.inference_mode(), amp_ctx:
            vecs = self._model.encode(
                model_inputs,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return np.asarray(vecs, dtype=np.float32)


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, np.float32(1e-12))


def build_news_text(df: pd.DataFrame, max_body_chars: int = 1000) -> list[str]:
    """Combine title and truncated body into model input strings."""
    if max_body_chars < 0:
        raise ValueError(f"max_body_chars must be non-negative, got {max_body_chars}")

    titles = df["title"].tolist() if "title" in df.columns else [None] * len(df)
    bodies = df["body"].tolist() if "body" in df.columns else [None] * len(df)

    texts: list[str] = []
    for title_val, body_val in zip(titles, bodies):
        title_str = "" if pd.isna(title_val) else str(title_val).strip()
        body_str = "" if pd.isna(body_val) else str(body_val)
        texts.append(f"{title_str}\n{body_str[:max_body_chars]}")
    return texts


def compute_zero_shot_prototype_scores(
    embeddings: np.ndarray,
    pos_vecs: np.ndarray,
    neg_vecs: np.ndarray,
) -> pd.DataFrame:
    """Compute mean cosine similarity to positive/negative prototypes and their diff."""
    emb = _l2_normalize(embeddings)
    n_rows = emb.shape[0]

    if n_rows == 0:
        empty = np.zeros((0,), dtype=np.float32)
        return pd.DataFrame(
            {
                "zs_fin_pos": empty,
                "zs_fin_neg": empty,
                "zs_fin_diff": empty,
            }
        )

    pos_norm = _l2_normalize(pos_vecs)
    neg_norm = _l2_normalize(neg_vecs)

    if pos_norm.ndim == 2 and pos_norm.shape[0] > 0:
        zs_pos = (emb @ pos_norm.T).mean(axis=1, dtype=np.float32)
    else:
        zs_pos = np.zeros((n_rows,), dtype=np.float32)

    if neg_norm.ndim == 2 and neg_norm.shape[0] > 0:
        zs_neg = (emb @ neg_norm.T).mean(axis=1, dtype=np.float32)
    else:
        zs_neg = np.zeros((n_rows,), dtype=np.float32)

    zs_diff = (zs_pos - zs_neg).astype(np.float32)
    return pd.DataFrame(
        {
            "zs_fin_pos": zs_pos.astype(np.float32),
            "zs_fin_neg": zs_neg.astype(np.float32),
            "zs_fin_diff": zs_diff,
        }
    )


def _is_valid_chunk(chunk_path: Path, expected_ids: list[str]) -> bool:
    if not chunk_path.exists():
        return False
    try:
        if pq.read_schema(chunk_path).names != _CHUNK_ARROW_SCHEMA.names:
            return False
        existing = pd.read_parquet(chunk_path, columns=["news_id"])
    except Exception:
        return False
    if len(existing) != len(expected_ids):
        return False
    return existing["news_id"].astype(str).tolist() == expected_ids


def _write_chunk_parquet(
    chunk_path: Path,
    news_ids: list[str],
    embeddings: np.ndarray,
    scores: pd.DataFrame,
) -> None:
    emb_f32 = np.ascontiguousarray(embeddings, dtype=np.float32)
    n_rows, dim = emb_f32.shape
    offsets = np.arange(0, (n_rows + 1) * dim, dim, dtype=np.int32)
    emb_array = pa.ListArray.from_arrays(
        offsets, pa.array(emb_f32.ravel(), type=pa.float32())
    )
    table = pa.table(
        {
            "news_id": pa.array(news_ids, type=pa.string()),
            "embedding": emb_array,
            "zs_fin_pos": pa.array(
                scores["zs_fin_pos"].to_numpy(dtype=np.float32), type=pa.float32()
            ),
            "zs_fin_neg": pa.array(
                scores["zs_fin_neg"].to_numpy(dtype=np.float32), type=pa.float32()
            ),
            "zs_fin_diff": pa.array(
                scores["zs_fin_diff"].to_numpy(dtype=np.float32), type=pa.float32()
            ),
        },
        schema=_CHUNK_ARROW_SCHEMA,
    )
    tmp_path = chunk_path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp_path)
    tmp_path.replace(chunk_path)


def extract_embeddings_chunked(
    news_df: pd.DataFrame,
    cfg: NlpConfig,
    output_dir: Path,
    encoder: EmbeddingBackend | None = None,
) -> Path:
    """Encode news texts in checkpointed chunks and merge into embeddings.parquet."""
    if cfg.checkpoint_every_rows <= 0:
        raise ValueError(
            f"checkpoint_every_rows must be positive, got {cfg.checkpoint_every_rows}"
        )

    out_root = Path(output_dir)
    chunks_dir = out_root / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_root / "embeddings.parquet"

    total_rows = len(news_df)
    if total_rows == 0:
        empty_table = pa.table(
            {
                "news_id": pa.array([], type=pa.string()),
                "embedding": pa.array([], type=pa.list_(pa.float32())),
                "zs_fin_pos": pa.array([], type=pa.float32()),
                "zs_fin_neg": pa.array([], type=pa.float32()),
                "zs_fin_diff": pa.array([], type=pa.float32()),
            },
            schema=_CHUNK_ARROW_SCHEMA,
        )
        pq.write_table(empty_table, final_path)
        return final_path

    chunk_size = cfg.checkpoint_every_rows
    chunk_specs: list[tuple[int, int, int, Path, list[str]]] = []
    for idx, start in enumerate(range(0, total_rows, chunk_size)):
        end = min(start + chunk_size, total_rows)
        chunk_path = chunks_dir / f"chunk_{idx:04d}.parquet"
        expected_ids = news_df.iloc[start:end]["news_id"].astype(str).tolist()
        chunk_specs.append((idx, start, end, chunk_path, expected_ids))

    pending_chunks = [
        spec for spec in chunk_specs if not _is_valid_chunk(spec[3], spec[4])
    ]

    if pending_chunks:
        active_encoder = (
            encoder if encoder is not None else BgeM3Backend(cfg.embed_model)
        )
        pos_vecs = (
            active_encoder.encode(list(cfg.pos_prototypes), cfg.batch_size)
            if cfg.pos_prototypes
            else np.zeros((0, 0), dtype=np.float32)
        )
        neg_vecs = (
            active_encoder.encode(list(cfg.neg_prototypes), cfg.batch_size)
            if cfg.neg_prototypes
            else np.zeros((0, 0), dtype=np.float32)
        )

        # Persist mean prototype vectors for C# single-dot-product Zero-Shot inference
        pos_norm = _l2_normalize(pos_vecs)
        neg_norm = _l2_normalize(neg_vecs)
        proto_payload = {
            "embed_model": cfg.embed_model,
            "pos_proto_vec": (
                pos_norm.mean(axis=0).astype(np.float32).tolist()
                if pos_norm.ndim == 2 and pos_norm.shape[0] > 0
                else []
            ),
            "neg_proto_vec": (
                neg_norm.mean(axis=0).astype(np.float32).tolist()
                if neg_norm.ndim == 2 and neg_norm.shape[0] > 0
                else []
            ),
        }
        proto_path = Path(output_dir) / "prototypes.json"
        proto_tmp = proto_path.with_suffix(".json.tmp")
        proto_tmp.write_text(json.dumps(proto_payload), encoding="utf-8")
        proto_tmp.replace(proto_path)

        for idx, start, end, chunk_path, expected_ids in pending_chunks:
            chunk_df = news_df.iloc[start:end]
            texts = build_news_text(chunk_df, max_body_chars=cfg.max_body_chars)
            embs = _l2_normalize(active_encoder.encode(texts, cfg.batch_size))
            scores = compute_zero_shot_prototype_scores(embs, pos_vecs, neg_vecs)
            _write_chunk_parquet(chunk_path, expected_ids, embs, scores)
            print(f"[Embed] Chunk {idx + 1}/{len(chunk_specs)} saved ({end:,}/{total_rows:,} rows)")

    tmp_final = final_path.with_suffix(".parquet.tmp")
    with pq.ParquetWriter(tmp_final, _CHUNK_ARROW_SCHEMA, compression="snappy") as writer:
        for spec in chunk_specs:
            writer.write_table(pq.read_table(spec[3]))
    tmp_final.replace(final_path)
    return final_path
