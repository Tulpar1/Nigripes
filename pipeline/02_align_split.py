"""5-minute macro context grid, diurnal 30-day Z-score, ATR% technical context, and regime-locked router."""

from __future__ import annotations

from bisect import bisect_right
from datetime import date, time
import logging
from typing import Any

import numpy as np
import pandas as pd

from pipeline.config_loader import RoutingConfig

logger = logging.getLogger(__name__)

_DIURNAL_BARS_PER_DAY = {
    "morning": 29,     # 10:05..12:25 (29 x 5m)
    "midday": 30,      # 12:30..14:55 (30 x 5m)
    "afternoon": 31,   # 15:00..17:30 (31 x 5m)
    "off_hours": 198,  # remaining 5m bars in 24h
}

_TECH_FEATURE_COLS = (
    "ret_5m",
    "ret_15m",
    "ret_1h",
    "ret_1d",
    "ret_5d",
    "vol_anomaly_20",
    "atr_14",
    "atr_pct",
    "close_pos_in_bar",
    "intraday_vwap_dev",
    "dist_from_day_high",
    "dist_from_5d_high",
    "prev_close",
    "bench_ret_15m",
    "bench_ret_1h",
    "bench_ret_1d",
    "bench_ret_5d",
    "rel_strength_15m",
    "rel_strength_1h",
)


def _ensure_utc_ns(series: pd.Series) -> pd.Series:
    """Convert any datetime-like Series to datetime64[ns, UTC]."""
    if len(series) == 0:
        return pd.Series(
            pd.DatetimeIndex([], tz="UTC").as_unit("ns"),
            index=series.index,
            dtype="datetime64[ns, UTC]",
        )
    ts = pd.to_datetime(series, utc=True)
    return ts.dt.as_unit("ns")


def _parse_hhmm(value: str) -> time:
    parts = value.strip().split(":")
    return time(int(parts[0]), int(parts[1]))


def _parse_bar_duration(interval: str) -> pd.Timedelta:
    text = str(interval).strip().lower()
    if text.endswith("m"):
        return pd.Timedelta(minutes=int(text[:-1]))
    if text.endswith("h"):
        return pd.Timedelta(hours=int(text[:-1]))
    if text.endswith("d"):
        return pd.Timedelta(days=int(text[:-1]))
    return pd.Timedelta(minutes=5)


def _assign_diurnal_blocks(utc_index: pd.DatetimeIndex, tz_name: str) -> np.ndarray:
    """Assign each UTC 5-min timestamp to its Europe/Istanbul intraday diurnal block."""
    local_idx = utc_index.tz_convert(tz_name)
    tod_minutes = local_idx.hour.to_numpy() * 60 + local_idx.minute.to_numpy()

    blocks = np.full(len(tod_minutes), "off_hours", dtype=object)
    blocks[(tod_minutes >= 605) & (tod_minutes < 750)] = "morning"
    blocks[(tod_minutes >= 750) & (tod_minutes < 900)] = "midday"
    blocks[(tod_minutes >= 900) & (tod_minutes <= 1050)] = "afternoon"
    return blocks


def _compute_diurnal_zscore(
    values: pd.Series,
    blocks: np.ndarray,
    window_days: int,
    min_periods_days: int,
    eps: float,
) -> pd.Series:
    """Compute strictly past (`closed='left'`) 30-day rolling Z-score within each diurnal block."""
    out = pd.Series(np.nan, index=values.index, dtype=np.float64)
    window_str = f"{int(window_days)}D"

    for block_name, bars_per_day in _DIURNAL_BARS_PER_DAY.items():
        mask = blocks == block_name
        if not np.any(mask):
            continue
        sub = values.loc[mask].astype(np.float64)
        min_periods = max(2, int(min_periods_days) * bars_per_day)
        roll = sub.rolling(window_str, min_periods=min_periods, closed="left")
        mean = roll.mean()
        std = roll.std(ddof=0)
        z = (sub - mean) / (std + float(eps))
        out.loc[mask] = z

    return out.astype(np.float32)


def build_macro_context_grid(
    macro_df: pd.DataFrame,
    cfg: RoutingConfig,
    tz_name: str = "Europe/Istanbul",
) -> pd.DataFrame:
    """Build a 5-minute UTC macro context grid with backward rolling windows and diurnal Z-scores."""
    if len(macro_df) == 0:
        return pd.DataFrame(
            {"timestamp": pd.Series(pd.DatetimeIndex([], tz="UTC").as_unit("ns"))}
        )

    work = macro_df.copy()
    work = work.loc[work["macro_scope"].notna()].copy()
    if len(work) == 0:
        return pd.DataFrame(
            {"timestamp": pd.Series(pd.DatetimeIndex([], tz="UTC").as_unit("ns"))}
        )
    work["published_at_utc"] = _ensure_utc_ns(work["published_at_utc"])
    work["macro_scope"] = work["macro_scope"].astype(str).str.strip()
    work = work.loc[work["macro_scope"] != ""].copy()
    if len(work) == 0:
        return pd.DataFrame(
            {"timestamp": pd.Series(pd.DatetimeIndex([], tz="UTC").as_unit("ns"))}
        )
    if "zs_fin_diff" not in work.columns:
        work["zs_fin_diff"] = np.float32(0.0)
    else:
        work["zs_fin_diff"] = pd.to_numeric(work["zs_fin_diff"], errors="coerce").fillna(0.0)

    # Ceil to 5-min boundary so bin timestamp T ONLY contains news with published_at_utc <= T.
    work["grid_ts"] = work["published_at_utc"].dt.ceil("5min").dt.as_unit("ns")

    min_ts = work["grid_ts"].min()
    max_ts = work["grid_ts"].max()
    ts_grid = pd.date_range(start=min_ts, end=max_ts, freq="5min", tz="UTC").as_unit("ns")
    blocks = _assign_diurnal_blocks(ts_grid, tz_name=tz_name)

    windows = sorted({int(w) for w in cfg.macro_windows_minutes}) if cfg.macro_windows_minutes else [60, 240]
    zscore_window_ref = 60 if 60 in windows else windows[0]

    grid_cols: dict[str, Any] = {"timestamp": ts_grid}

    scopes = sorted(work["macro_scope"].dropna().unique().tolist())
    for scope in scopes:
        prefix = f"{scope.lower()}_"
        scope_df = work.loc[work["macro_scope"] == scope]
        grouped = scope_df.groupby("grid_ts", sort=True)["zs_fin_diff"].agg(
            count="size",
            sum_diff="sum",
        )
        counts_5m = grouped["count"].reindex(ts_grid, fill_value=0.0).astype(np.float64)
        sum_diff_5m = grouped["sum_diff"].reindex(ts_grid, fill_value=0.0).astype(np.float64)

        count_ref_series: pd.Series | None = None
        diff_ref_series: pd.Series | None = None

        for w in windows:
            n_bars = max(1, w // 5)
            roll_count = counts_5m.rolling(n_bars, min_periods=1).sum()
            roll_sum_diff = sum_diff_5m.rolling(n_bars, min_periods=1).sum()
            roll_mean_diff = pd.Series(
                np.where(roll_count > 0.0, roll_sum_diff / np.maximum(roll_count, 1.0), 0.0),
                index=ts_grid,
                dtype=np.float64,
            )

            grid_cols[f"{prefix}count_{w}m"] = roll_count.astype(np.float32).to_numpy()
            grid_cols[f"{prefix}zs_fin_diff_{w}m"] = roll_mean_diff.astype(np.float32).to_numpy()

            if w == zscore_window_ref:
                count_ref_series = roll_count
                diff_ref_series = roll_mean_diff

        assert count_ref_series is not None and diff_ref_series is not None
        vol_z = _compute_diurnal_zscore(
            count_ref_series,
            blocks=blocks,
            window_days=cfg.zscore_window_days,
            min_periods_days=cfg.zscore_min_periods_days,
            eps=cfg.zscore_eps,
        )
        diff_z = _compute_diurnal_zscore(
            diff_ref_series,
            blocks=blocks,
            window_days=cfg.zscore_window_days,
            min_periods_days=cfg.zscore_min_periods_days,
            eps=cfg.zscore_eps,
        )
        grid_cols[f"{prefix}vol_zscore"] = vol_z.to_numpy()
        grid_cols[f"{prefix}zs_fin_diff_zscore"] = diff_z.to_numpy()

    out = pd.DataFrame(grid_cols)
    out["timestamp"] = _ensure_utc_ns(out["timestamp"])
    return out.sort_values("timestamp", ascending=True, kind="mergesort").reset_index(drop=True)


def compute_technical_context(
    ohlcv_df: pd.DataFrame,
    benchmark_ticker: str,
    cfg: RoutingConfig,
    tz_name: str = "Europe/Istanbul",
) -> pd.DataFrame:
    """Compute strictly backward technical indicators, ATR%, and benchmark-relative strength."""
    if len(ohlcv_df) == 0:
        cols = ["timestamp", "bar_close_ts", "ticker", "open", "high", "low", "close", "volume", *_TECH_FEATURE_COLS]
        empty = pd.DataFrame({c: pd.Series(dtype="float32") for c in cols})
        empty["timestamp"] = pd.Series(pd.DatetimeIndex([], tz="UTC").as_unit("ns"))
        empty["bar_close_ts"] = pd.Series(pd.DatetimeIndex([], tz="UTC").as_unit("ns"))
        empty["ticker"] = pd.Series(dtype="object")
        return empty

    work = ohlcv_df.copy()
    work["timestamp"] = _ensure_utc_ns(work["timestamp"])
    interval_val = str(work["interval"].iloc[0]) if "interval" in work.columns and len(work) > 0 else "5m"
    bar_duration = _parse_bar_duration(interval_val)
    bar_minutes = max(1, int(bar_duration.total_seconds() // 60))

    bars_15m = max(1, 15 // bar_minutes)
    bars_1h = max(1, 60 // bar_minutes)

    work = work.sort_values(["ticker", "timestamp"], ascending=True, kind="mergesort").reset_index(drop=True)
    work["bar_close_ts"] = (work["timestamp"] + bar_duration).dt.as_unit("ns")
    work["_local_date"] = work["timestamp"].dt.tz_convert(tz_name).dt.date

    for col in ("open", "high", "low", "close", "volume"):
        work[col] = pd.to_numeric(work[col], errors="coerce").astype(np.float64)

    # Per-ticker previous trading day's final close and strictly backward 5-day context.
    daily_stats = (
        work.groupby(["ticker", "_local_date"], sort=True)
        .agg(close=("close", "last"), day_high=("high", "max"))
        .reset_index()
    )
    d_grp = daily_stats.groupby("ticker", sort=False)
    daily_stats["prev_close"] = d_grp["close"].shift(1)
    daily_stats["prev_close_5d"] = d_grp["close"].shift(5)
    daily_stats["prev_5d_high"] = d_grp["day_high"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).max()
    )
    work = work.merge(
        daily_stats[["ticker", "_local_date", "prev_close", "prev_close_5d", "prev_5d_high"]],
        on=["ticker", "_local_date"],
        how="left",
    )

    grp = work.groupby("ticker", sort=False)
    work["ret_5m"] = grp["close"].pct_change(1)
    work["ret_15m"] = grp["close"].pct_change(bars_15m)
    work["ret_1h"] = grp["close"].pct_change(bars_1h)
    work["ret_1d"] = np.where(
        work["prev_close"].notna() & (work["prev_close"] > 0.0),
        (work["close"] - work["prev_close"]) / work["prev_close"],
        np.nan,
    )
    work["ret_5d"] = np.where(
        work["prev_close_5d"].notna() & (work["prev_close_5d"] > 0.0),
        (work["close"] - work["prev_close_5d"]) / work["prev_close_5d"],
        np.nan,
    )

    bar_range = work["high"] - work["low"]
    work["close_pos_in_bar"] = np.where(
        bar_range > 1e-8,
        (work["close"] - work["low"]) / bar_range,
        0.5,
    )

    # Strictly backward per-day cumulative VWAP deviation and distance from day high
    typical_price = (work["high"] + work["low"] + work["close"]) / 3.0
    work["_tp_vol"] = typical_price * work["volume"]
    day_grp = work.groupby(["ticker", "_local_date"], sort=False)
    cum_tp_vol = day_grp["_tp_vol"].cumsum()
    cum_vol = day_grp["volume"].cumsum()
    vwap = np.where(cum_vol > 0.0, cum_tp_vol / cum_vol, work["close"])
    work["intraday_vwap_dev"] = np.where(vwap > 0.0, (work["close"] - vwap) / vwap, 0.0)
    day_high = day_grp["high"].cummax()
    work["dist_from_day_high"] = np.where(day_high > 0.0, (work["close"] - day_high) / day_high, 0.0)
    high_5d = np.fmax(day_high.to_numpy(dtype=np.float64), work["prev_5d_high"].to_numpy(dtype=np.float64))
    work["dist_from_5d_high"] = np.where(
        np.isfinite(high_5d) & (high_5d > 0.0),
        (work["close"].to_numpy(dtype=np.float64) - high_5d) / high_5d,
        0.0,
    )

    vol_mean = grp["volume"].transform(
        lambda s: s.rolling(int(cfg.vol_anomaly_window), min_periods=1).mean()
    )
    work["vol_anomaly_20"] = np.where(vol_mean > 0.0, work["volume"] / vol_mean, 0.0)

    prev_bar_close = grp["close"].shift(1)
    hl = work["high"] - work["low"]
    hc = (work["high"] - prev_bar_close).abs()
    lc = (work["low"] - prev_bar_close).abs()
    true_range = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    work["_tr"] = true_range
    work["atr_14"] = work.groupby("ticker", sort=False)["_tr"].transform(
        lambda s: s.rolling(int(cfg.atr_period), min_periods=1).mean()
    )
    work["atr_pct"] = np.where(work["close"] > 0.0, work["atr_14"] / work["close"], np.nan)

    # Benchmark alignment on exact timestamp; exclude rows missing a benchmark bar.
    bench = (
        work.loc[work["ticker"] == benchmark_ticker, ["timestamp", "ret_15m", "ret_1h", "ret_1d", "ret_5d"]]
        .rename(
            columns={
                "ret_15m": "bench_ret_15m",
                "ret_1h": "bench_ret_1h",
                "ret_1d": "bench_ret_1d",
                "ret_5d": "bench_ret_5d",
            }
        )
        .drop_duplicates(subset=["timestamp"], keep="last")
    )
    bench["_has_benchmark"] = True

    work = work.merge(bench, on="timestamp", how="left")
    missing_mask = work["_has_benchmark"].isna()
    missing_count = int(missing_mask.sum())
    if missing_count > 0:
        logger.warning(
            "Dropping %d rows from technical context due to missing benchmark (%s) bar.",
            missing_count,
            benchmark_ticker,
        )
        work = work.loc[~missing_mask].copy()

    work["rel_strength_15m"] = work["ret_15m"] - work["bench_ret_15m"]
    work["rel_strength_1h"] = work["ret_1h"] - work["bench_ret_1h"]

    work = work.drop(columns=["_local_date", "_tr", "_tp_vol", "_has_benchmark"])

    for col in ("open", "high", "low", "close", "volume", *_TECH_FEATURE_COLS):
        work[col] = work[col].astype(np.float32)

    work["timestamp"] = _ensure_utc_ns(work["timestamp"])
    work["bar_close_ts"] = _ensure_utc_ns(work["bar_close_ts"])
    return work.sort_values(["ticker", "bar_close_ts"], ascending=True, kind="mergesort").reset_index(drop=True)


def _map_overnight_target_date(
    local_date: date,
    local_time: time,
    trading_dates: list[date],
    trading_dates_set: set[date],
    overnight_start: time,
    overnight_cutoff: time,
) -> date | None:
    """Return the target trading date if an event belongs to Kanal B (Overnight), else None."""
    if local_date in trading_dates_set:
        if local_time < overnight_cutoff:
            return local_date
        if local_time >= overnight_start:
            idx = bisect_right(trading_dates, local_date)
            return trading_dates[idx] if idx < len(trading_dates) else None
        return None

    # Non-trading day (weekend or holiday): rolls up into the next trading date.
    idx = bisect_right(trading_dates, local_date)
    return trading_dates[idx] if idx < len(trading_dates) else None


def _compute_overnight_duration_hours(
    target_date: date,
    trading_dates: list[date],
    tz_name: str,
) -> float:
    """Hours from previous trading day's 18:00 to target trading day's 10:00 in local time."""
    idx = bisect_right(trading_dates, target_date) - 1
    if idx > 0:
        prev_date = trading_dates[idx - 1]
    else:
        prev_date = (pd.Timestamp(target_date) - pd.Timedelta(days=1)).date()

    prev_1800 = pd.Timestamp(f"{prev_date.isoformat()} 18:00:00", tz=tz_name)
    target_1000 = pd.Timestamp(f"{target_date.isoformat()} 10:00:00", tz=tz_name)
    return float((target_1000 - prev_1800).total_seconds() / 3600.0)


def _merge_macro_asof(
    df: pd.DataFrame,
    macro_grid_df: pd.DataFrame,
    left_time_col: str,
) -> pd.DataFrame:
    if len(df) == 0 or len(macro_grid_df) == 0:
        return df

    left = df.sort_values(left_time_col, ascending=True, kind="mergesort").reset_index(drop=True)
    left[left_time_col] = _ensure_utc_ns(left[left_time_col])

    right = macro_grid_df.copy()
    right["timestamp"] = _ensure_utc_ns(right["timestamp"])
    right = right.sort_values("timestamp", ascending=True, kind="mergesort").reset_index(drop=True)

    merged = pd.merge_asof(
        left,
        right,
        left_on=left_time_col,
        right_on="timestamp",
        direction="backward",
    )
    if "timestamp" in merged.columns and left_time_col != "timestamp":
        merged = merged.rename(columns={"timestamp": "macro_grid_ts_utc"})
    return merged


def _merge_tech_asof(
    df: pd.DataFrame,
    tech_df: pd.DataFrame,
    left_time_col: str,
) -> pd.DataFrame:
    if len(df) == 0 or len(tech_df) == 0:
        return df

    left = df.sort_values(left_time_col, ascending=True, kind="mergesort").reset_index(drop=True)
    left[left_time_col] = _ensure_utc_ns(left[left_time_col])

    keep_cols = ["ticker", "bar_close_ts"] + [c for c in _TECH_FEATURE_COLS if c in tech_df.columns]
    right = tech_df[keep_cols].copy()
    right["bar_close_ts"] = _ensure_utc_ns(right["bar_close_ts"])
    right = right.sort_values("bar_close_ts", ascending=True, kind="mergesort").reset_index(drop=True)

    return pd.merge_asof(
        left,
        right,
        left_on=left_time_col,
        right_on="bar_close_ts",
        by="ticker",
        direction="backward",
    )


def _compute_overnight_vol_zscore(
    overnight_df: pd.DataFrame,
    cfg: RoutingConfig,
    trading_dates: list[date],
    decision_hhmm: str,
    tz_name: str,
) -> pd.Series:
    """Compute strictly past (`closed='left'`) 30-night rolling Z-score across all trading nights per ticker."""
    out = pd.Series(np.nan, index=overnight_df.index, dtype=np.float64)
    window_str = f"{int(cfg.zscore_window_days)}D"
    min_periods = max(2, int(cfg.zscore_min_periods_days))

    # Nights with an observable preceding trading close in trading_dates.
    base_nights = trading_dates[1:] if len(trading_dates) > 1 else trading_dates

    for _, group in overnight_df.groupby("ticker", sort=False):
        ordered = group.sort_values("decision_ts_utc", ascending=True, kind="mergesort")
        event_dates = set(ordered["target_trading_date"].tolist())
        full_dates = sorted(set(base_nights) | event_dates)
        full_ts = pd.DatetimeIndex(
            [
                pd.Timestamp(f"{d.isoformat()} {decision_hhmm}", tz=tz_name).tz_convert("UTC")
                for d in full_dates
            ]
        ).as_unit("ns")

        event_series = pd.Series(
            ordered["overnight_news_per_hour"].astype(np.float64).to_numpy(),
            index=pd.DatetimeIndex(ordered["decision_ts_utc"]).as_unit("ns"),
        )
        full_series = event_series.reindex(full_ts, fill_value=0.0)

        roll = full_series.rolling(window_str, min_periods=min_periods, closed="left")
        mean = roll.mean()
        std = roll.std(ddof=0)
        z_full = (full_series - mean) / (std + float(cfg.zscore_eps))
        out.loc[ordered.index] = z_full.reindex(event_series.index).to_numpy()

    return out.astype(np.float32)


def _build_first_bar_features(
    ohlcv_df: pd.DataFrame,
    tech_df: pd.DataFrame,
    tz_name: str,
) -> pd.DataFrame:
    """Extract first 5-min bar (10:00) per (target_trading_date, ticker) for post_open_1005 regime."""
    if len(ohlcv_df) == 0:
        return pd.DataFrame(
            columns=["target_trading_date", "ticker", "opening_gap_ratio", "first_5m_ret", "first_5m_vol_ratio"]
        )

    work = ohlcv_df.copy()
    work["timestamp"] = _ensure_utc_ns(work["timestamp"])
    local_ts = work["timestamp"].dt.tz_convert(tz_name)
    work["target_trading_date"] = local_ts.dt.date
    work["_local_time"] = local_ts.dt.time

    # First bar at 10:00 (or earliest bar in [10:00, 10:05)).
    first_bars = (
        work.loc[(work["_local_time"] >= time(10, 0)) & (work["_local_time"] < time(10, 5))]
        .sort_values(["ticker", "target_trading_date", "timestamp"], kind="mergesort")
        .groupby(["target_trading_date", "ticker"], as_index=False)
        .first()
    )
    if len(first_bars) == 0:
        return pd.DataFrame(
            columns=["target_trading_date", "ticker", "opening_gap_ratio", "first_5m_ret", "first_5m_vol_ratio"]
        )

    # Merge prev_close and vol_anomaly_20 from tech_df on (ticker, timestamp).
    if len(tech_df) > 0 and "prev_close" in tech_df.columns:
        tech_ref = tech_df[["ticker", "timestamp", "prev_close", "vol_anomaly_20"]].drop_duplicates(
            subset=["ticker", "timestamp"], keep="last"
        )
        first_bars = first_bars.merge(tech_ref, on=["ticker", "timestamp"], how="left")
    else:
        first_bars["prev_close"] = np.nan
        first_bars["vol_anomaly_20"] = np.nan

    o = first_bars["open"].astype(np.float64)
    c = first_bars["close"].astype(np.float64)
    pc = first_bars["prev_close"].astype(np.float64)

    first_bars["opening_gap_ratio"] = np.where(pc.notna() & (pc > 0.0), (o - pc) / pc, np.nan).astype(np.float32)
    first_bars["first_5m_ret"] = np.where(o > 0.0, (c - o) / o, np.nan).astype(np.float32)
    first_bars["first_5m_vol_ratio"] = first_bars["vol_anomaly_20"].astype(np.float32)

    return first_bars[
        ["target_trading_date", "ticker", "opening_gap_ratio", "first_5m_ret", "first_5m_vol_ratio"]
    ]


def _attach_intraday_post_news_5m(
    intraday_df: pd.DataFrame,
    tech_df: pd.DataFrame,
    tz_name: str,
) -> pd.DataFrame:
    """Attach the first completed 5m reaction bar strictly after published_at_utc (post_news_5m regime).

    Sets `decision_ts_utc = reaction_bar_close_ts` so downstream labeling enters strictly at the
    next bar open (zero look-ahead), mirroring Overnight's `post_open_1005` regime.
    """
    if len(intraday_df) == 0 or len(tech_df) == 0:
        return intraday_df

    t_work = tech_df[["ticker", "timestamp", "bar_close_ts", "open", "high", "low", "close", "vol_anomaly_20"]].copy()
    t_work["timestamp"] = _ensure_utc_ns(t_work["timestamp"])
    t_work["bar_close_ts"] = _ensure_utc_ns(t_work["bar_close_ts"])
    t_work = t_work.sort_values(["ticker", "timestamp"], kind="mergesort")

    lookup: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for ticker, grp in t_work.groupby("ticker", sort=False):
        ts_ns = grp["timestamp"].astype("int64").to_numpy()
        close_ts_ns = grp["bar_close_ts"].astype("int64").to_numpy()
        local_dates = grp["timestamp"].dt.tz_convert(tz_name).dt.date.to_numpy()
        o = grp["open"].to_numpy(dtype=np.float64)
        h = grp["high"].to_numpy(dtype=np.float64)
        l = grp["low"].to_numpy(dtype=np.float64)
        c = grp["close"].to_numpy(dtype=np.float64)
        vol = grp["vol_anomaly_20"].to_numpy(dtype=np.float64)
        rng = h - l
        bar_ret = np.where(o > 0.0, (c - o) / o, 0.0).astype(np.float32)
        bar_cpos = np.where(rng > 1e-8, (c - l) / rng, 0.5).astype(np.float32)
        lookup[str(ticker)] = (ts_ns, close_ts_ns, local_dates, bar_ret, bar_cpos, vol.astype(np.float32), ts_ns)

    ev_ts_idx = pd.DatetimeIndex(_ensure_utc_ns(intraday_df["published_at_utc"]))
    ev_ts_ns = ev_ts_idx.asi8
    ev_dates = ev_ts_idx.tz_convert(tz_name).date
    tickers = intraday_df["ticker"].astype(str).tolist()

    kept_pos: list[int] = []
    dec_ns: list[int] = []
    n_ret: list[float] = []
    n_cpos: list[float] = []
    n_vol: list[float] = []

    for pos, (ticker, ts_val, ev_d) in enumerate(zip(tickers, ev_ts_ns, ev_dates)):
        arrs = lookup.get(ticker)
        if arrs is None:
            continue
        ts_arr, close_ts_arr, dates_arr, ret_arr, cpos_arr, vol_arr, _ = arrs
        # First bar starting strictly after published_at_utc on the same trading day
        idx = int(np.searchsorted(ts_arr, int(ts_val), side="right"))
        if idx >= len(ts_arr) or dates_arr[idx] != ev_d:
            continue
        kept_pos.append(pos)
        dec_ns.append(int(close_ts_arr[idx]))
        n_ret.append(float(ret_arr[idx]))
        n_cpos.append(float(cpos_arr[idx]))
        n_vol.append(float(vol_arr[idx]))

    if not kept_pos:
        out = intraday_df.iloc[0:0].copy()
        out["decision_ts_utc"] = pd.Series(pd.DatetimeIndex([], tz="UTC").as_unit("ns"), dtype="datetime64[ns, UTC]")
        out["news_bar_ret"] = pd.Series(dtype="float32")
        out["news_bar_close_pos"] = pd.Series(dtype="float32")
        out["news_bar_vol_ratio"] = pd.Series(dtype="float32")
        return out

    out = intraday_df.iloc[kept_pos].copy().reset_index(drop=True)
    out["decision_ts_utc"] = pd.to_datetime(dec_ns, unit="ns", utc=True).as_unit("ns")
    out["news_bar_ret"] = np.asarray(n_ret, dtype=np.float32)
    out["news_bar_close_pos"] = np.asarray(n_cpos, dtype=np.float32)
    out["news_bar_vol_ratio"] = np.asarray(n_vol, dtype=np.float32)
    return out


def route_and_align(
    events_df: pd.DataFrame,
    macro_grid_df: pd.DataFrame,
    tech_df: pd.DataFrame,
    ohlcv_df: pd.DataFrame,
    cfg: RoutingConfig,
    tz_name: str = "Europe/Istanbul",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Route events to Kanal A (Intraday) and Kanal B (Overnight) with regime lock and warm-up filter."""
    if len(events_df) == 0:
        return events_df.copy(), pd.DataFrame()

    work = events_df.copy()
    work["published_at_utc"] = _ensure_utc_ns(work["published_at_utc"])

    ohlcv_ts = _ensure_utc_ns(ohlcv_df["timestamp"]) if len(ohlcv_df) > 0 else pd.Series(dtype="datetime64[ns, UTC]")
    trading_dates = sorted(ohlcv_ts.dt.tz_convert(tz_name).dt.date.unique().tolist())
    trading_dates_set = set(trading_dates)

    # Determine earliest data timestamp for warm-up filtering.
    candidate_mins: list[pd.Timestamp] = []
    if len(work) > 0:
        candidate_mins.append(work["published_at_utc"].min())
    if len(ohlcv_ts) > 0:
        candidate_mins.append(ohlcv_ts.min())
    if len(macro_grid_df) > 0 and "timestamp" in macro_grid_df.columns:
        candidate_mins.append(_ensure_utc_ns(macro_grid_df["timestamp"]).min())
    min_data_ts = min(candidate_mins) if candidate_mins else pd.NaT

    intraday_start = _parse_hhmm(cfg.intraday_start)
    intraday_end = _parse_hhmm(cfg.intraday_end)
    overnight_start = time(18, 0)
    overnight_cutoff = time(9, 50) if cfg.overnight_regime == "pre_open_0955" else time(10, 0)

    local_ts = work["published_at_utc"].dt.tz_convert(tz_name)
    local_dates = local_ts.dt.date.tolist()
    local_times = local_ts.dt.time.tolist()

    intraday_mask: list[bool] = []
    overnight_targets: list[date | None] = []

    for d, t in zip(local_dates, local_times):
        is_intraday = (d in trading_dates_set) and (intraday_start <= t <= intraday_end)
        intraday_mask.append(is_intraday)
        if is_intraday:
            overnight_targets.append(None)
        else:
            overnight_targets.append(
                _map_overnight_target_date(
                    local_date=d,
                    local_time=t,
                    trading_dates=trading_dates,
                    trading_dates_set=trading_dates_set,
                    overnight_start=overnight_start,
                    overnight_cutoff=overnight_cutoff,
                )
            )

    # --- Kanal A: Intraday ---
    intraday_df = work.loc[intraday_mask].copy().reset_index(drop=True)
    if len(intraday_df) > 0:
        in_local = pd.DatetimeIndex(intraday_df["published_at_utc"]).tz_convert(tz_name)
        intraday_df["minutes_since_open"] = (
            (in_local.hour.to_numpy() * 60 + in_local.minute.to_numpy()) - 600
        ).astype(np.float32)
        intraday_df = _merge_macro_asof(intraday_df, macro_grid_df, left_time_col="published_at_utc")
        intraday_df = _merge_tech_asof(intraday_df, tech_df, left_time_col="published_at_utc")
        if cfg.intraday_regime == "post_news_5m":
            intraday_df = _attach_intraday_post_news_5m(intraday_df, tech_df, tz_name=tz_name)

    # --- Kanal B: Overnight ---
    work["_target_trading_date"] = overnight_targets
    ov_raw = work.loc[work["_target_trading_date"].notna()].copy()

    if len(ov_raw) > 0:
        decision_hhmm = "10:05:00" if cfg.overnight_regime == "post_open_1005" else "09:55:00"
        agg_rows: list[dict[str, Any]] = []

        for (target_d, ticker), grp in ov_raw.groupby(["_target_trading_date", "ticker"], sort=True):
            grp_sorted = grp.sort_values("published_at_utc", ascending=True, kind="mergesort")
            decision_ts_utc = pd.Timestamp(
                f"{target_d.isoformat()} {decision_hhmm}", tz=tz_name
            ).tz_convert("UTC")

            # Exponential time-decay weights favoring more recent overnight news.
            age_hours = (
                (decision_ts_utc - grp_sorted["published_at_utc"]).dt.total_seconds().to_numpy(dtype=np.float64)
                / 3600.0
            )
            age_hours = np.maximum(age_hours, 0.0)
            weights = np.exp(-age_hours / 8.0)
            w_sum = float(weights.sum())
            weights = weights / w_sum if w_sum > 0.0 else np.full(len(grp_sorted), 1.0 / len(grp_sorted))

            # Time-weighted average embedding.
            if "embedding" in grp_sorted.columns:
                emb_mat = np.vstack(
                    [np.asarray(v, dtype=np.float32).reshape(-1) for v in grp_sorted["embedding"].tolist()]
                )
                avg_emb = (weights[:, None] * emb_mat).sum(axis=0).astype(np.float32)
            else:
                avg_emb = None

            # Zero-shot sentiment aggregation.
            zs_diff_vals = (
                pd.to_numeric(grp_sorted["zs_fin_diff"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                if "zs_fin_diff" in grp_sorted.columns
                else np.zeros(len(grp_sorted), dtype=np.float64)
            )
            zs_diff_weighted = float(np.dot(weights, zs_diff_vals))
            extreme_idx = int(np.argmax(np.abs(zs_diff_vals)))
            zs_diff_extreme = float(zs_diff_vals[extreme_idx])

            zs_pos_weighted = (
                float(
                    np.dot(
                        weights,
                        pd.to_numeric(grp_sorted["zs_fin_pos"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
                    )
                )
                if "zs_fin_pos" in grp_sorted.columns
                else 0.0
            )
            zs_neg_weighted = (
                float(
                    np.dot(
                        weights,
                        pd.to_numeric(grp_sorted["zs_fin_neg"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
                    )
                )
                if "zs_fin_neg" in grp_sorted.columns
                else 0.0
            )

            # Prefer KAP source & disclosureClass if any news in the night is KAP.
            sources = grp_sorted["source"].astype(str).tolist() if "source" in grp_sorted.columns else []
            kap_indices = [i for i, s in enumerate(sources) if s.strip().lower() == "kap"]
            if kap_indices:
                chosen_source = "kap"
                last_kap_idx = kap_indices[-1]
                chosen_disc = (
                    str(grp_sorted["disclosureClass"].iloc[last_kap_idx])
                    if "disclosureClass" in grp_sorted.columns
                    else "DIGER_KAP"
                )
            else:
                chosen_source = sources[-1] if sources else "unknown"
                chosen_disc = (
                    str(grp_sorted["disclosureClass"].iloc[-1])
                    if "disclosureClass" in grp_sorted.columns
                    else "NON_KAP"
                )

            duration_h = _compute_overnight_duration_hours(target_d, trading_dates, tz_name=tz_name)
            news_count = len(grp_sorted)
            news_per_hour = news_count / duration_h if duration_h > 0.0 else float(news_count)

            row_dict: dict[str, Any] = {
                "news_id": str(grp_sorted["news_id"].iloc[-1]) if "news_id" in grp_sorted.columns else "",
                "target_trading_date": target_d,
                "ticker": ticker,
                "decision_ts_utc": decision_ts_utc,
                "source": chosen_source,
                "disclosureClass": chosen_disc,
                "ticker_count": np.int32(grp_sorted["ticker_count"].min())
                if "ticker_count" in grp_sorted.columns
                else np.int32(1),
                "overnight_news_count": np.int32(news_count),
                "overnight_duration_hours": np.float32(duration_h),
                "overnight_news_per_hour": np.float32(news_per_hour),
                "zs_fin_pos": np.float32(zs_pos_weighted),
                "zs_fin_neg": np.float32(zs_neg_weighted),
                "zs_fin_diff": np.float32(zs_diff_weighted),
                "zs_fin_diff_extreme": np.float32(zs_diff_extreme),
            }
            if "llm_direction" in grp_sorted.columns:
                llm_dir = pd.to_numeric(grp_sorted["llm_direction"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                llm_surp = pd.to_numeric(grp_sorted["llm_surprise"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                llm_mat = pd.to_numeric(grp_sorted["llm_materiality"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                llm_cat = pd.to_numeric(grp_sorted["llm_is_catalyst"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                llm_imp = pd.to_numeric(grp_sorted["llm_impact_signed"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                ext_imp_idx = int(np.argmax(np.abs(llm_imp)))
                row_dict["llm_direction"] = np.float32(np.dot(weights, llm_dir))
                row_dict["llm_surprise"] = np.float32(np.max(llm_surp))
                row_dict["llm_materiality"] = np.float32(np.max(llm_mat))
                row_dict["llm_is_catalyst"] = np.float32(np.max(llm_cat))
                if "llm_priced_in" in grp_sorted.columns:
                    llm_pr = pd.to_numeric(grp_sorted["llm_priced_in"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                    row_dict["llm_priced_in"] = np.float32(np.dot(weights, llm_pr))
                if "llm_confidence" in grp_sorted.columns:
                    llm_cf = pd.to_numeric(grp_sorted["llm_confidence"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                    row_dict["llm_confidence"] = np.float32(np.max(llm_cf))
                row_dict["llm_impact_signed"] = np.float32(np.dot(weights, llm_imp))
                row_dict["llm_impact_extreme"] = np.float32(llm_imp[ext_imp_idx])
            if "kap_signal_score" in grp_sorted.columns:
                kap_sig = pd.to_numeric(grp_sorted["kap_signal_score"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                ext_kap_idx = int(np.argmax(np.abs(kap_sig)))
                row_dict["kap_is_official"] = np.float32(
                    np.max(pd.to_numeric(grp_sorted["kap_is_official"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64))
                )
                row_dict["kap_bedelsiz_pct"] = np.float32(
                    np.max(pd.to_numeric(grp_sorted["kap_bedelsiz_pct"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64))
                )
                row_dict["kap_bedelli_pct"] = np.float32(
                    np.max(pd.to_numeric(grp_sorted["kap_bedelli_pct"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64))
                )
                row_dict["kap_terp_factor"] = np.float32(
                    np.min(pd.to_numeric(grp_sorted["kap_terp_factor"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64))
                )
                row_dict["kap_spk_stage"] = np.float32(
                    np.max(pd.to_numeric(grp_sorted["kap_spk_stage"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64))
                )
                row_dict["kap_contract_rev_pct"] = np.float32(
                    np.max(pd.to_numeric(grp_sorted["kap_contract_rev_pct"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64))
                )
                if "kap_contract_value_tl" in grp_sorted.columns:
                    row_dict["kap_contract_value_tl"] = np.float32(
                        np.max(pd.to_numeric(grp_sorted["kap_contract_value_tl"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64))
                    )
                row_dict["kap_dividend_signal"] = np.float32(
                    pd.to_numeric(grp_sorted["kap_dividend_signal"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)[ext_kap_idx]
                )
                row_dict["kap_buyback_signal"] = np.float32(
                    np.max(pd.to_numeric(grp_sorted["kap_buyback_signal"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64))
                )
                row_dict["kap_event_polarity"] = np.float32(
                    pd.to_numeric(grp_sorted["kap_event_polarity"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)[ext_kap_idx]
                )
                row_dict["kap_signal_score"] = np.float32(kap_sig[ext_kap_idx])
                row_dict["kap_event_strength"] = np.float32(np.max(np.abs(kap_sig)))
            if avg_emb is not None:
                row_dict["embedding"] = avg_emb
            # Keep compact headline/body snippet of the strongest news item for Paradigm #3 fine-tuned Transformer
            if "title" in grp_sorted.columns:
                rep_idx = ext_kap_idx if "kap_signal_score" in grp_sorted.columns else extreme_idx
                t_str = str(grp_sorted["title"].iloc[rep_idx] or "").strip()
                b_str = str(grp_sorted["body"].iloc[rep_idx] or "").strip()[:500] if "body" in grp_sorted.columns else ""
                row_dict["title"] = t_str
                row_dict["body"] = b_str
            agg_rows.append(row_dict)

        overnight_df = pd.DataFrame(agg_rows)
        overnight_df["decision_ts_utc"] = _ensure_utc_ns(overnight_df["decision_ts_utc"])
        overnight_df = overnight_df.sort_values(
            ["decision_ts_utc", "ticker"], ascending=True, kind="mergesort"
        ).reset_index(drop=True)

        overnight_df["overnight_vol_zscore"] = _compute_overnight_vol_zscore(
            overnight_df,
            cfg=cfg,
            trading_dates=trading_dates,
            decision_hhmm=decision_hhmm,
            tz_name=tz_name,
        )

        # Regime-locked opening features: ONLY for post_open_1005.
        if cfg.overnight_regime == "post_open_1005":
            first_bar_feats = _build_first_bar_features(ohlcv_df, tech_df, tz_name=tz_name)
            overnight_df = overnight_df.merge(
                first_bar_feats,
                on=["target_trading_date", "ticker"],
                how="left",
            )

        overnight_df = _merge_macro_asof(overnight_df, macro_grid_df, left_time_col="decision_ts_utc")
        overnight_df = _merge_tech_asof(overnight_df, tech_df, left_time_col="decision_ts_utc")
    else:
        overnight_df = pd.DataFrame()

    # --- Warm-Up Rule ---
    if cfg.warmup_days > 0 and pd.notna(min_data_ts):
        warmup_cutoff = min_data_ts + pd.Timedelta(days=int(cfg.warmup_days))
        if len(intraday_df) > 0:
            intraday_df = intraday_df.loc[intraday_df["published_at_utc"] >= warmup_cutoff].reset_index(drop=True)
        if len(overnight_df) > 0:
            overnight_df = overnight_df.loc[overnight_df["decision_ts_utc"] >= warmup_cutoff].reset_index(drop=True)

    return intraday_df, overnight_df
