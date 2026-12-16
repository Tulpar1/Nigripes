"""Zero-shot News -> Sector -> Company macro event router for BIST100.

Solves the rare-event (N=1) spillover problem (e.g., China lifting Turkish poultry
import ban -> BANVT, EU steel quotas -> EREGL/KRDMD, Brent oil spikes -> THYAO/TUPRS,
TCMB rate cuts / mortgage campaigns -> EKGYO/AKBNK) without requiring historical
supervised training samples per rare event.

Outputs 3 strictly causal, dense features per ticker event:
  - sector_macro_sentiment_240m: 4h rolling directional sentiment of TR/Global news
    matching this ticker's BIST sector (combining BGE-M3 zs_fin_diff + sector cues).
  - sector_macro_shock_240m: 4h rolling peak-magnitude directional shock (preserves
    rare high-impact sector catalysts without diluting them into a mean).
  - sector_macro_vol_zscore: 30-day rolling z-score of abnormal news volume hitting
    this ticker's sector.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
import yaml

SECTOR_FEATURE_COLS = (
    "sector_macro_sentiment_240m",
    "sector_macro_shock_240m",
    "sector_macro_vol_zscore",
)

_TR_LOWER_MAP = str.maketrans(
    {
        "İ": "i",
        "I": "ı",
        "Ğ": "ğ",
        "Ü": "ü",
        "Ş": "ş",
        "Ö": "ö",
        "Ç": "ç",
    }
)


def _tr_lower(text: str) -> str:
    return text.translate(_TR_LOWER_MAP).lower()


@dataclass(frozen=True)
class SectorSpec:
    name: str
    tickers: tuple[str, ...]
    kw_regex: re.Pattern[str]
    pos_regex: re.Pattern[str] | None
    neg_regex: re.Pattern[str] | None


@dataclass(frozen=True)
class SectorRegistry:
    sectors: dict[str, SectorSpec]
    ticker_to_sector: dict[str, str]


def _compile_terms(terms: list[str]) -> re.Pattern[str] | None:
    cleaned = [re.escape(_tr_lower(t.strip())) for t in terms if t and t.strip()]
    if not cleaned:
        return None
    return re.compile("|".join(cleaned))


def load_sector_registry(yaml_path: str | Path | None = None) -> SectorRegistry:
    """Load BIST100 sector definitions from config/bist_sectors.yaml."""
    if yaml_path is None:
        yaml_path = Path(__file__).resolve().parent.parent / "config" / "bist_sectors.yaml"
    path = Path(yaml_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    sectors_raw = raw.get("sectors", {})

    sectors: dict[str, SectorSpec] = {}
    ticker_to_sector: dict[str, str] = {}
    for sec_name, spec in sectors_raw.items():
        tickers = tuple(str(t).strip().upper() for t in spec.get("tickers", []) if str(t).strip())
        kw_re = _compile_terms(spec.get("keywords", []))
        if kw_re is None:
            continue
        pos_re = _compile_terms(spec.get("positive_cues", []))
        neg_re = _compile_terms(spec.get("negative_cues", []))
        sectors[sec_name] = SectorSpec(
            name=sec_name,
            tickers=tickers,
            kw_regex=kw_re,
            pos_regex=pos_re,
            neg_regex=neg_re,
        )
        for t in tickers:
            ticker_to_sector[t] = sec_name

    return SectorRegistry(sectors=sectors, ticker_to_sector=ticker_to_sector)


def score_macro_news_for_sectors(
    title: str,
    body: str = "",
    zs_fin_diff: float = 0.0,
    registry: SectorRegistry | None = None,
) -> list[dict[str, Any]]:
    """Route a single macro/global news item to affected BIST sectors & tickers (Phase 2 ready)."""
    reg = registry or load_sector_registry()
    text = _tr_lower(f"{title or ''}\n{str(body or '')[:1200]}")
    base_sent = float(zs_fin_diff) if np.isfinite(zs_fin_diff) else 0.0

    hits: list[dict[str, Any]] = []
    for sec_name, spec in reg.sectors.items():
        kw_matches = spec.kw_regex.findall(text)
        if not kw_matches:
            continue
        pos_hits = len(spec.pos_regex.findall(text)) if spec.pos_regex else 0
        neg_hits = len(spec.neg_regex.findall(text)) if spec.neg_regex else 0

        cue_delta = 0.0
        if pos_hits > 0 or neg_hits > 0:
            cue_delta = float(np.clip((pos_hits - neg_hits) * 0.5, -1.5, 1.5))

        # Sector-specific cue overrides raw sentiment when explicit domain direction exists
        if cue_delta != 0.0:
            direction_score = float(np.clip(cue_delta + 0.5 * base_sent, -2.0, 2.0))
        else:
            direction_score = float(np.clip(base_sent * 2.0, -2.0, 2.0))

        # Weight by keyword density (capped) to reflect topical focus
        focus_mult = min(1.5, 0.8 + 0.25 * len(set(kw_matches)))
        shock_score = float(np.clip(direction_score * focus_mult, -2.5, 2.5))

        hits.append(
            {
                "sector": sec_name,
                "tickers": list(spec.tickers),
                "direction_score": direction_score,
                "shock_score": shock_score,
                "matched_terms": sorted(set(kw_matches))[:5],
            }
        )
    return hits


def build_sector_context_grid(
    macro_df: pd.DataFrame,
    registry: SectorRegistry | None = None,
    window_minutes: int = 240,
    zscore_window_days: int = 30,
) -> pd.DataFrame:
    """Build strictly causal 5-minute sector macro sentiment & shock grid."""
    reg = registry or load_sector_registry()
    empty_cols = ["timestamp", "sector", *SECTOR_FEATURE_COLS]
    if len(macro_df) == 0 or not reg.sectors:
        empty = pd.DataFrame({c: pd.Series(dtype="float32") for c in empty_cols})
        empty["timestamp"] = pd.Series(pd.DatetimeIndex([], tz="UTC").as_unit("ns"))
        empty["sector"] = pd.Series(dtype="object")
        return empty

    ts_utc = pd.to_datetime(macro_df["published_at_utc"], utc=True).dt.as_unit("ns")
    grid_ts_series = ts_utc.dt.ceil("5min")
    grid_ts_arr = grid_ts_series.to_numpy()
    titles = macro_df["title"].astype(str).tolist() if "title" in macro_df.columns else [""] * len(macro_df)
    bodies = macro_df["body"].astype(str).tolist() if "body" in macro_df.columns else [""] * len(macro_df)
    zs_vals = (
        pd.to_numeric(macro_df["zs_fin_diff"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        if "zs_fin_diff" in macro_df.columns
        else np.zeros(len(macro_df), dtype=np.float64)
    )

    # Collect per-sector event records in a single fast pass
    sec_records: dict[str, list[tuple[Any, float, float]]] = {s: [] for s in reg.sectors}
    for i in range(len(macro_df)):
        text = _tr_lower(f"{titles[i]}\n{bodies[i][:900]}")
        base_sent = float(zs_vals[i])
        g_ts = grid_ts_arr[i]
        for sec_name, spec in reg.sectors.items():
            if not spec.kw_regex.search(text):
                continue
            pos_hits = 1 if (spec.pos_regex and spec.pos_regex.search(text)) else 0
            neg_hits = 1 if (spec.neg_regex and spec.neg_regex.search(text)) else 0
            cue_delta = (pos_hits - neg_hits) * 0.6
            if cue_delta != 0.0:
                sent = float(np.clip(cue_delta + 0.5 * base_sent, -2.0, 2.0))
            else:
                sent = float(np.clip(base_sent * 2.0, -2.0, 2.0))
            sec_records[sec_name].append((g_ts, sent, sent))

    min_ts = grid_ts_series.min() if len(grid_ts_series) > 0 else pd.NaT
    max_ts = grid_ts_series.max() if len(grid_ts_series) > 0 else pd.NaT
    if pd.isna(min_ts) or pd.isna(max_ts):
        empty = pd.DataFrame({c: pd.Series(dtype="float32") for c in empty_cols})
        empty["timestamp"] = pd.Series(pd.DatetimeIndex([], tz="UTC").as_unit("ns"))
        empty["sector"] = pd.Series(dtype="object")
        return empty

    n_bars_w = max(1, int(window_minutes) // 5)
    n_bars_1h = 12
    z_bars = max(n_bars_1h * 24, int(zscore_window_days) * 288)
    ts_grid = pd.date_range(
        start=min_ts,
        end=max_ts + pd.Timedelta(minutes=int(window_minutes) + 5),
        freq="5min",
        tz="UTC",
    ).as_unit("ns")

    sector_frames: list[pd.DataFrame] = []
    for sec_name, recs in sec_records.items():
        if not recs:
            continue
        rec_df = pd.DataFrame(recs, columns=["grid_ts", "sent", "shock"])
        rec_df["grid_ts"] = pd.to_datetime(rec_df["grid_ts"], utc=True).dt.as_unit("ns")

        grouped = rec_df.groupby("grid_ts", sort=True).agg(
            cnt=("sent", "size"),
            sum_sent=("sent", "sum"),
            max_pos=("shock", "max"),
            min_neg=("shock", "min"),
        )
        cnt_5m = grouped["cnt"].reindex(ts_grid, fill_value=0.0).astype(np.float64)
        sum_sent_5m = grouped["sum_sent"].reindex(ts_grid, fill_value=0.0).astype(np.float64)
        max_pos_5m = grouped["max_pos"].reindex(ts_grid, fill_value=0.0).astype(np.float64)
        min_neg_5m = grouped["min_neg"].reindex(ts_grid, fill_value=0.0).astype(np.float64)

        roll_cnt = cnt_5m.rolling(n_bars_w, min_periods=1).sum()
        roll_sum = sum_sent_5m.rolling(n_bars_w, min_periods=1).sum()
        roll_mean = np.where(roll_cnt > 0.0, roll_sum / np.maximum(roll_cnt, 1.0), 0.0)

        roll_max_pos = max_pos_5m.rolling(n_bars_w, min_periods=1).max().to_numpy()
        roll_min_neg = min_neg_5m.rolling(n_bars_w, min_periods=1).min().to_numpy()
        # Preserve whichever extreme (positive or negative shock) has larger magnitude
        roll_shock = np.where(np.abs(roll_max_pos) >= np.abs(roll_min_neg), roll_max_pos, roll_min_neg)

        # Rolling 30-day z-score of 60m sector news count (strictly causal)
        cnt_1h = cnt_5m.rolling(n_bars_1h, min_periods=1).sum()
        mean_30d = cnt_1h.rolling(z_bars, min_periods=288).mean().shift(1)
        std_30d = cnt_1h.rolling(z_bars, min_periods=288).std().shift(1)
        vol_z = np.where(
            np.isfinite(std_30d) & (std_30d > 1e-6),
            np.clip((cnt_1h - mean_30d) / std_30d, -5.0, 10.0),
            0.0,
        )

        # Keep only rows where any feature is non-zero (keeps grid compact & fast to merge_asof)
        # Wait: we need exact backward-fill reset to 0 after 240m expires, so keep change points!
        active = (roll_cnt.to_numpy() > 0.0) | (np.abs(vol_z) > 1e-6)
        # Include 1 bar right after active turns False so merge_asof decays cleanly back to 0.0
        prev_active = np.concatenate(([False], active[:-1]))
        keep = active | prev_active
        if not np.any(keep):
            continue

        sec_df = pd.DataFrame(
            {
                "timestamp": ts_grid[keep],
                "sector": sec_name,
                "sector_macro_sentiment_240m": roll_mean[keep].astype(np.float32),
                "sector_macro_shock_240m": roll_shock[keep].astype(np.float32),
                "sector_macro_vol_zscore": vol_z[keep].astype(np.float32),
            }
        )
        sector_frames.append(sec_df)

    if not sector_frames:
        empty = pd.DataFrame({c: pd.Series(dtype="float32") for c in empty_cols})
        empty["timestamp"] = pd.Series(pd.DatetimeIndex([], tz="UTC").as_unit("ns"))
        empty["sector"] = pd.Series(dtype="object")
        return empty

    out = pd.concat(sector_frames, ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True).dt.as_unit("ns")
    return out.sort_values(["timestamp", "sector"], ascending=True, kind="mergesort").reset_index(drop=True)


def merge_sector_context(
    events_df: pd.DataFrame,
    sector_grid: pd.DataFrame,
    left_time_col: str,
    registry: SectorRegistry | None = None,
) -> pd.DataFrame:
    """Strictly backward merge_asof of sector macro context onto routed intraday/overnight events."""
    out = events_df.copy()
    if len(out) == 0:
        for col in SECTOR_FEATURE_COLS:
            out[col] = pd.Series(dtype="float32")
        return out

    reg = registry or load_sector_registry()
    out["_sector"] = (
        out["ticker"].astype(str).str.strip().str.upper().map(reg.ticker_to_sector).fillna("__UNKNOWN__")
    )

    if len(sector_grid) == 0:
        for col in SECTOR_FEATURE_COLS:
            out[col] = np.float32(0.0)
        return out.drop(columns=["_sector"])

    out["_orig_order"] = np.arange(len(out), dtype=np.int64)
    out[left_time_col] = pd.to_datetime(out[left_time_col], utc=True).dt.as_unit("ns")
    left_sorted = out.sort_values(left_time_col, ascending=True, kind="mergesort")
    right_sorted = sector_grid.rename(columns={"sector": "_sector"}).sort_values(
        "timestamp", ascending=True, kind="mergesort"
    )

    merged = pd.merge_asof(
        left_sorted,
        right_sorted,
        left_on=left_time_col,
        right_on="timestamp",
        by="_sector",
        direction="backward",
    )
    merged = merged.sort_values("_orig_order", ascending=True, kind="mergesort").drop(
        columns=["_orig_order", "_sector", "timestamp"], errors="ignore"
    ).reset_index(drop=True)

    for col in SECTOR_FEATURE_COLS:
        if col in merged.columns:
            merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(0.0).astype(np.float32)
        else:
            merged[col] = np.float32(0.0)
    return merged
