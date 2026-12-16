"""Canonical schema normalization and contract validation for news and OHLCV data."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

REQUIRED_NEWS_BASE_COLUMNS = (
    "news_id",
    "has_exact_time",
    "source",
    "language",
    "title",
    "body",
    "scope",
    "tickers",
)

REQUIRED_OHLCV_COLUMNS = (
    "timestamp",
    "ticker",
    "open",
    "high",
    "low",
    "close",
    "volume",
)

_TR_FOLD_MAP = str.maketrans(
    {
        "İ": "i",
        "I": "i",
        "ı": "i",
        "Ş": "s",
        "ş": "s",
        "Ğ": "g",
        "ğ": "g",
        "Ü": "u",
        "ü": "u",
        "Ö": "o",
        "ö": "o",
        "Ç": "c",
        "ç": "c",
    }
)

_KAP_CLASS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "FINANSAL_RAPOR",
        re.compile(
            r"\b(finansal rapor\w*|finansal tablo\w*|bilanco\w*|kar zarar|faaliyet rapor\w*|mali tablo\w*|bagimsiz denetim\w*)\b"
        ),
    ),
    (
        "YENI_IS",
        re.compile(
            r"\b(yeni is iliskisi|is iliskisi|ihale\w*|sozlesme\w*|siparis\w*|anlasma\w*)\b"
        ),
    ),
    (
        "TEMETTU",
        re.compile(r"\b(temettu\w*|kar payi\w*)\b"),
    ),
    (
        "SERMAYE",
        re.compile(
            r"\b(sermaye artir\w*|sermaye azalt\w*|bedelli\w*|bedelsiz\w*|kayitli sermaye)\b"
        ),
    ),
    (
        "ODA_GENEL",
        re.compile(r"\b(ozel durum aciklamas\w*|genel kurul\w*)\b"),
    ),
)


def _fold_turkish(text: str) -> str:
    return text.translate(_TR_FOLD_MAP).lower()


def _to_utc_series(series: pd.Series, naive_tz: str) -> pd.Series:
    """Convert naive, tz-aware, or mixed timestamp series to datetime64[ns, UTC]."""
    if len(series) == 0:
        return pd.Series(
            pd.DatetimeIndex([], tz="UTC").as_unit("ns"),
            index=series.index,
            dtype="datetime64[ns, UTC]",
        )

    if isinstance(series.dtype, pd.DatetimeTZDtype):
        return series.dt.tz_convert("UTC").dt.as_unit("ns")

    if pd.api.types.is_datetime64_any_dtype(series):
        return series.dt.tz_localize(naive_tz).dt.tz_convert("UTC").dt.as_unit("ns")

    def _parse_one(val: object) -> pd.Timestamp:
        if pd.isna(val):
            return pd.NaT
        ts = pd.Timestamp(val)
        if pd.isna(ts):
            return pd.NaT
        if ts.tzinfo is None:
            ts = ts.tz_localize(naive_tz)
        return ts.tz_convert("UTC")

    parsed = [_parse_one(v) for v in series.tolist()]
    idx = pd.DatetimeIndex(parsed)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    idx = idx.as_unit("ns")
    return pd.Series(idx, index=series.index)


def derive_kap_disclosure_class(title: object, source: object) -> str:
    """Classify a news headline into a canonical KAP disclosure class or NON_KAP."""
    if pd.isna(source) or str(source).strip().lower() != "kap":
        return "NON_KAP"

    if pd.isna(title):
        return "DIGER_KAP"

    folded = _fold_turkish(str(title))
    for label, pattern in _KAP_CLASS_PATTERNS:
        if pattern.search(folded):
            return label
    return "DIGER_KAP"


def validate_news_contract(
    df: pd.DataFrame, include_global_macro: bool = False
) -> pd.DataFrame:
    """Validate master_news contract, normalize UTC timestamp and disclosureClass."""
    missing = [col for col in REQUIRED_NEWS_BASE_COLUMNS if col not in df.columns]
    has_ts_plus3 = "published_at_utc+3" in df.columns
    has_ts_utc = "published_at_utc" in df.columns
    if not has_ts_plus3 and not has_ts_utc:
        missing.append("published_at_utc+3")

    if missing:
        raise ValueError(f"Missing required master_news columns: {missing}")

    out = df.copy()

    if has_ts_utc and not has_ts_plus3:
        out["published_at_utc"] = _to_utc_series(out["published_at_utc"], naive_tz="UTC")
    else:
        source_col = "published_at_utc+3" if has_ts_plus3 else "published_at_utc"
        out["published_at_utc"] = _to_utc_series(
            out[source_col], naive_tz="Europe/Istanbul"
        )

    if "disclosureClass" not in out.columns:
        out["disclosureClass"] = [
            derive_kap_disclosure_class(t, s)
            for t, s in zip(out["title"], out["source"])
        ]
    else:
        null_mask = out["disclosureClass"].isna() | (
            out["disclosureClass"].astype(str).str.strip() == ""
        )
        if null_mask.any():
            derived = [
                derive_kap_disclosure_class(t, s)
                for t, s in zip(
                    out.loc[null_mask, "title"], out.loc[null_mask, "source"]
                )
            ]
            out.loc[null_mask, "disclosureClass"] = derived

    if not include_global_macro:
        out = out.loc[out["scope"] != "GLOBAL_MACRO"]

    out = out.sort_values("published_at_utc", ascending=True, kind="mergesort")
    return out.reset_index(drop=True)


def normalize_ohlcv(
    df: pd.DataFrame,
    interval: str = "5m",
    tz_source: str = "Europe/Istanbul",
) -> pd.DataFrame:
    """Normalize OHLCV DataFrame to UTC timestamps, float32 prices/volume, and deduplicated order."""
    out = df.copy()
    if "timestamp" not in out.columns and "bar_time" in out.columns:
        out = out.rename(columns={"bar_time": "timestamp"})

    missing = [col for col in REQUIRED_OHLCV_COLUMNS if col not in out.columns]
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {missing}")

    out["timestamp"] = _to_utc_series(out["timestamp"], naive_tz=tz_source)

    for col in ("open", "high", "low", "close", "volume"):
        out[col] = out[col].astype(np.float32)

    out["interval"] = str(interval)
    out = out.sort_values(["ticker", "timestamp"], ascending=True, kind="mergesort")
    out = out.drop_duplicates(subset=["ticker", "timestamp"], keep="last")
    return out.reset_index(drop=True)
