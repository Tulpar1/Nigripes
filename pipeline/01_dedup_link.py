"""Role splitting (<= 3 event vs >= 4 macro) and layered 24-hour sliding-window deduplication."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pipeline.config_loader import DedupConfig

_ZERO_SHOT_COLS = ("zs_fin_pos", "zs_fin_neg", "zs_fin_diff")
_KAP_UPDATE_COLS = ("source", "title", "body", "disclosureClass")


def _normalize_ticker_list(value: object) -> list[str]:
    """Normalize a ticker container (list, ndarray, None, NaN, scalar) to clean strings."""
    if value is None:
        return []
    if isinstance(value, (np.ndarray, list, tuple, set, pd.Series, pd.Index)):
        items = value.tolist() if isinstance(value, np.ndarray) else list(value)
        cleaned: list[str] = []
        for item in items:
            if item is None or (isinstance(item, float) and np.isnan(item)):
                continue
            text = str(item).strip()
            if text:
                cleaned.append(text)
        return cleaned
    if isinstance(value, float) and np.isnan(value):
        return []
    text = str(value).strip()
    return [text] if text else []


def _l2_normalize_vec(vec: object) -> np.ndarray:
    """Convert an embedding vector to a 1D L2-normalized float32 ndarray."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr
    return (arr / np.float32(norm)).astype(np.float32, copy=False)


def _is_kap_source(source: object) -> bool:
    if source is None or (isinstance(source, float) and np.isnan(source)):
        return False
    return str(source).strip().lower() == "kap"


def split_event_and_macro(
    news_df: pd.DataFrame, max_tickers_per_event: int = 3
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split normalized news into per-ticker events (<= max_tickers_per_event) and macro stream."""
    if len(news_df) == 0:
        events_empty = news_df.drop(columns=["tickers"], errors="ignore").copy()
        events_empty["ticker"] = pd.Series(dtype="object")
        events_empty["ticker_count"] = pd.Series(dtype="int32")

        macro_empty = news_df.copy()
        macro_empty["ticker_count"] = pd.Series(dtype="int32")
        macro_empty["macro_scope"] = pd.Series(dtype="object")
        return events_empty, macro_empty

    work = news_df.copy()
    normalized_tickers = [_normalize_ticker_list(v) for v in work["tickers"].tolist()]
    work["tickers"] = normalized_tickers
    work["ticker_count"] = np.array(
        [len(t) for t in normalized_tickers], dtype=np.int32
    )

    is_ticker_scope = work["scope"].astype(str) == "TICKER"
    is_event = (
        is_ticker_scope
        & (work["ticker_count"] >= 1)
        & (work["ticker_count"] <= int(max_tickers_per_event))
    )

    events_raw = work.loc[is_event].copy()
    if len(events_raw) > 0:
        events_ticker_df = events_raw.explode("tickers", ignore_index=True).rename(
            columns={"tickers": "ticker"}
        )
        events_ticker_df["ticker_count"] = events_ticker_df["ticker_count"].astype(
            np.int32
        )
    else:
        events_ticker_df = events_raw.drop(columns=["tickers"]).copy()
        events_ticker_df["ticker"] = pd.Series(dtype="object")
        events_ticker_df["ticker_count"] = pd.Series(dtype="int32")

    macro_stream_df = work.loc[~is_event].copy().reset_index(drop=True)
    if len(macro_stream_df) > 0:
        macro_scope = np.where(
            macro_stream_df["scope"].astype(str) == "TICKER",
            "TR_MACRO",
            macro_stream_df["scope"].astype(str),
        )
        macro_stream_df["macro_scope"] = macro_scope
        macro_stream_df["ticker_count"] = macro_stream_df["ticker_count"].astype(
            np.int32
        )
    else:
        macro_stream_df["macro_scope"] = pd.Series(dtype="object")
        macro_stream_df["ticker_count"] = pd.Series(dtype="int32")

    return events_ticker_df, macro_stream_df


def _dedup_chronological_group(
    group_df: pd.DataFrame,
    norm_embeddings: dict[str, np.ndarray],
    window_hours: int,
    threshold: float,
    preserve_kap_source: bool,
    track_kap_flag: bool,
) -> pd.DataFrame:
    """Apply chronological sliding-window cosine deduplication to a single group."""
    if len(group_df) == 0:
        out = group_df.copy()
        if track_kap_flag and "has_kap_confirmation" not in out.columns:
            out["has_kap_confirmation"] = pd.Series(dtype="bool")
        return out

    sorted_df = group_df.sort_values(
        "published_at_utc", ascending=True, kind="mergesort"
    ).reset_index(drop=True)

    ts_utc = pd.to_datetime(sorted_df["published_at_utc"], utc=True).dt.as_unit("ns")
    ts_ns = ts_utc.astype("int64").to_numpy()
    window_ns = int(pd.Timedelta(hours=window_hours).value)

    records: list[dict[str, Any]] = sorted_df.to_dict("records")
    kept_records: list[dict[str, Any]] = []
    kept_ts_ns: list[int] = []
    kept_vecs: list[np.ndarray] = []

    active_start = 0
    active_matrix: np.ndarray | None = None

    for row, curr_ns in zip(records, ts_ns):
        news_id = str(row["news_id"])
        if news_id not in norm_embeddings:
            raise KeyError(f"Missing embedding for news_id={news_id}")
        curr_vec = norm_embeddings[news_id]

        if track_kap_flag and "has_kap_confirmation" not in row:
            row["has_kap_confirmation"] = _is_kap_source(row.get("source"))

        prev_active_start = active_start
        while active_start < len(kept_ts_ns) and (curr_ns - kept_ts_ns[active_start]) > window_ns:
            active_start += 1

        if active_start != prev_active_start:
            active_matrix = (
                np.vstack(kept_vecs[active_start:])
                if active_start < len(kept_vecs)
                else None
            )

        is_dup = False
        if active_matrix is not None and len(active_matrix) > 0:
            sims = active_matrix @ curr_vec
            best_rel_idx = int(np.argmax(sims))
            max_sim = float(sims[best_rel_idx])
            if max_sim > threshold:
                is_dup = True
                if preserve_kap_source:
                    kept_idx = active_start + best_rel_idx
                    kept_row = kept_records[kept_idx]
                    if _is_kap_source(row.get("source")) and not _is_kap_source(
                        kept_row.get("source")
                    ):
                        # Keep earliest breaking timestamp while upgrading to official KAP metadata.
                        for col in _KAP_UPDATE_COLS:
                            if col in row:
                                kept_row[col] = row[col]
                        if track_kap_flag:
                            kept_row["has_kap_confirmation"] = True

        if not is_dup:
            kept_records.append(row)
            kept_ts_ns.append(int(curr_ns))
            kept_vecs.append(curr_vec)
            if active_matrix is None:
                active_matrix = curr_vec.reshape(1, -1)
            else:
                active_matrix = np.vstack((active_matrix, curr_vec.reshape(1, -1)))

    result = pd.DataFrame.from_records(kept_records, columns=sorted_df.columns.tolist())
    if track_kap_flag:
        result["has_kap_confirmation"] = [
            bool(r.get("has_kap_confirmation", False)) for r in kept_records
        ]
    return result


def deduplicate_events_by_ticker(
    events_df: pd.DataFrame,
    embeddings_map: dict[str, np.ndarray],
    window_hours: int = 24,
    threshold: float = 0.85,
    preserve_kap_source: bool = True,
) -> pd.DataFrame:
    """Deduplicate ticker-level events strictly within each ticker over a sliding 24h window."""
    if len(events_df) == 0:
        out = events_df.copy()
        if "has_kap_confirmation" not in out.columns:
            out["has_kap_confirmation"] = pd.Series(dtype="bool")
        return out

    norm_embeddings = {
        str(k): _l2_normalize_vec(v) for k, v in embeddings_map.items()
    }

    deduped_groups: list[pd.DataFrame] = []
    for _, group in events_df.groupby("ticker", sort=False):
        deduped_groups.append(
            _dedup_chronological_group(
                group_df=group,
                norm_embeddings=norm_embeddings,
                window_hours=window_hours,
                threshold=threshold,
                preserve_kap_source=preserve_kap_source,
                track_kap_flag=True,
            )
        )

    combined = pd.concat(deduped_groups, ignore_index=True)
    combined = combined.sort_values(
        "published_at_utc", ascending=True, kind="mergesort"
    ).reset_index(drop=True)
    return combined


def deduplicate_macro_global(
    macro_df: pd.DataFrame,
    embeddings_map: dict[str, np.ndarray],
    window_hours: int = 24,
    threshold: float = 0.85,
) -> pd.DataFrame:
    """Deduplicate macro stream globally in chronological order over a sliding 24h window."""
    if len(macro_df) == 0:
        return macro_df.copy()

    norm_embeddings = {
        str(k): _l2_normalize_vec(v) for k, v in embeddings_map.items()
    }

    return _dedup_chronological_group(
        group_df=macro_df,
        norm_embeddings=norm_embeddings,
        window_hours=window_hours,
        threshold=threshold,
        preserve_kap_source=False,
        track_kap_flag=False,
    )


def run_split_and_dedup(
    news_df: pd.DataFrame,
    embeddings_df: pd.DataFrame,
    cfg: DedupConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge embedding/zero-shot features, split event vs macro roles, and deduplicate."""
    embed_cols = ["news_id", "embedding"] + [
        col for col in _ZERO_SHOT_COLS if col in embeddings_df.columns
    ]
    merged = news_df.merge(
        embeddings_df[embed_cols],
        on="news_id",
        how="left",
    )

    embeddings_map = {
        str(nid): np.asarray(vec, dtype=np.float32)
        for nid, vec in zip(
            embeddings_df["news_id"].tolist(),
            embeddings_df["embedding"].tolist(),
        )
    }

    events_raw, macro_raw = split_event_and_macro(
        merged, max_tickers_per_event=cfg.max_tickers_per_event
    )

    events_dedup = deduplicate_events_by_ticker(
        events_raw,
        embeddings_map=embeddings_map,
        window_hours=cfg.dedup_window_hours,
        threshold=cfg.dedup_cosine_threshold,
        preserve_kap_source=cfg.preserve_kap_source,
    )
    macro_dedup = deduplicate_macro_global(
        macro_raw,
        embeddings_map=embeddings_map,
        window_hours=cfg.dedup_window_hours,
        threshold=cfg.dedup_cosine_threshold,
    )
    return events_dedup, macro_dedup
