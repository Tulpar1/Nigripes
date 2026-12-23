"""Pure multi-horizon benchmark-adjusted alpha triple-barrier labeling."""

from __future__ import annotations

from datetime import date
import logging
from typing import Any, Literal

import numpy as np
import pandas as pd

from pipeline.config_loader import LabelingConfig

logger = logging.getLogger(__name__)

_LABEL_OUTPUT_COLS = (
    "entry_price",
    "bench_entry_price",
    "entry_ts",
    "tp_pct",
    "sl_pct",
    "y_short",
    "label_end_ts_short",
    "realized_alpha_short",
    "y_mid",
    "label_end_ts_mid",
    "realized_alpha_mid",
)


def _ensure_utc_ns(series: pd.Series) -> pd.Series:
    """Convert a datetime-like Series to datetime64[ns, UTC]."""
    if len(series) == 0:
        return pd.Series(
            pd.DatetimeIndex([], tz="UTC").as_unit("ns"),
            index=series.index,
            dtype="datetime64[ns, UTC]",
        )
    return pd.to_datetime(series, utc=True).dt.as_unit("ns")


def _parse_hhmm_seconds(value: str) -> int:
    """Parse HH:MM string into seconds since midnight."""
    parts = value.strip().split(":")
    return int(parts[0]) * 3600 + int(parts[1]) * 60


def _parse_bar_duration_ns(ohlcv_df: pd.DataFrame) -> int:
    """Infer bar duration in nanoseconds from ohlcv_df['interval'] (default 5m)."""
    interval_val = str(ohlcv_df["interval"].iloc[0]).strip().lower() if "interval" in ohlcv_df.columns and len(ohlcv_df) > 0 else "5m"
    if interval_val.endswith("m"):
        delta = pd.Timedelta(minutes=int(interval_val[:-1]))
    elif interval_val.endswith("h"):
        delta = pd.Timedelta(hours=int(interval_val[:-1]))
    elif interval_val.endswith("d"):
        delta = pd.Timedelta(days=int(interval_val[:-1]))
    else:
        delta = pd.Timedelta(minutes=5)
    return int(delta.as_unit("ns").value)


def _empty_labeled_frame(events_df: pd.DataFrame) -> pd.DataFrame:
    """Return an empty DataFrame preserving input columns plus labeling output columns and dtypes."""
    out = events_df.iloc[0:0].copy()
    float_cols = {
        "entry_price",
        "bench_entry_price",
        "tp_pct",
        "sl_pct",
        "realized_alpha_short",
        "realized_alpha_mid",
    }
    int_cols = {"y_short", "y_mid"}
    ts_cols = {"entry_ts", "label_end_ts_short", "label_end_ts_mid"}

    for col in _LABEL_OUTPUT_COLS:
        if col in float_cols:
            out[col] = pd.Series(dtype="float32")
        elif col in int_cols:
            out[col] = pd.Series(dtype="int8")
        elif col in ts_cols:
            out[col] = pd.Series(pd.DatetimeIndex([], tz="UTC").as_unit("ns"), dtype="datetime64[ns, UTC]")
    return out


def _scan_triple_barrier(
    entry_idx: int,
    horizon_bars: int,
    entry_price: float,
    bench_entry_price: float,
    tp_pct: float,
    sl_pct: float,
    bar_duration_ns: int,
    ts_ns: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
    bench_ts_ns: np.ndarray,
    bench_close_arr: np.ndarray,
    bench_entry_close: float,
    label_mode: str = "alpha",
    mfe_target_pct: float = 0.015,
    mfe_max_adverse_pct: float = 0.025,
    directional_min_ret: float = 0.005,
) -> tuple[int, int, float]:
    """Scan forward up to horizon_bars (already EOD-capped) for triple-barrier, MFE, or directional hit."""
    end_idx = min(len(ts_ns) - 1, entry_idx + max(1, int(horizon_bars)) - 1)
    label = 0
    hit_idx = end_idx
    last_bench_close = bench_entry_close
    end_bench_close = bench_entry_close

    if label_mode == "directional_up":
        bar_ts = int(ts_ns[end_idx])
        b_pos = int(np.searchsorted(bench_ts_ns, bar_ts))
        if b_pos < len(bench_ts_ns) and int(bench_ts_ns[b_pos]) == bar_ts:
            b_close = float(bench_close_arr[b_pos])
            if np.isfinite(b_close):
                end_bench_close = b_close
        end_ret = (float(close_arr[end_idx]) - entry_price) / entry_price
        if end_ret >= float(directional_min_ret):
            label = 1
        elif end_ret <= -float(directional_min_ret):
            label = -1
        else:
            label = 0
        label_end_ts_ns = int(ts_ns[end_idx]) + bar_duration_ns
        realized_alpha = end_ret - (end_bench_close - bench_entry_price) / bench_entry_price
        return label, label_end_ts_ns, realized_alpha

    for j in range(entry_idx, end_idx + 1):
        bar_ts = int(ts_ns[j])
        b_pos = int(np.searchsorted(bench_ts_ns, bar_ts))
        if b_pos < len(bench_ts_ns) and int(bench_ts_ns[b_pos]) == bar_ts:
            b_close = float(bench_close_arr[b_pos])
            if np.isfinite(b_close):
                last_bench_close = b_close

        bench_ret = (last_bench_close - bench_entry_price) / bench_entry_price
        stock_high_ret = (float(high_arr[j]) - entry_price) / entry_price
        stock_low_ret = (float(low_arr[j]) - entry_price) / entry_price
        alpha_high = stock_high_ret - bench_ret
        alpha_low = stock_low_ret - bench_ret

        if label_mode == "mfe_up":
            hit_tp = stock_high_ret >= float(mfe_target_pct)
            hit_sl = stock_low_ret <= -float(mfe_max_adverse_pct)
        elif label_mode == "absolute":
            hit_tp = stock_high_ret >= tp_pct
            hit_sl = stock_low_ret <= -sl_pct
        elif label_mode == "absolute_and_alpha":
            hit_tp = (stock_high_ret >= tp_pct) and (alpha_high > 0.0)
            hit_sl = stock_low_ret <= -sl_pct
        else:
            hit_tp = alpha_high >= tp_pct
            hit_sl = alpha_low <= -sl_pct
        end_bench_close = last_bench_close

        if hit_tp and hit_sl:
            label = 0
            hit_idx = j
            break
        if hit_tp:
            label = 1
            hit_idx = j
            break
        if hit_sl:
            label = -1
            hit_idx = j
            break

    label_end_ts_ns = int(ts_ns[hit_idx]) + bar_duration_ns
    realized_alpha = (
        (float(close_arr[hit_idx]) - entry_price) / entry_price
        - (end_bench_close - bench_entry_price) / bench_entry_price
    )
    return label, label_end_ts_ns, realized_alpha


def _build_ohlcv_lookup(
    ohlcv_df: pd.DataFrame,
    benchmark_ticker: str,
    eod_cap_sec: int,
    tz_name: str,
) -> tuple[
    dict[tuple[str, date], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Index per-(ticker, local_date) EOD-capped bars and benchmark lookup arrays."""
    work = ohlcv_df.copy()
    work["timestamp"] = _ensure_utc_ns(work["timestamp"])
    work = work.sort_values(["ticker", "timestamp"], ascending=True, kind="mergesort")
    work = work.drop_duplicates(subset=["ticker", "timestamp"], keep="last").reset_index(drop=True)

    for col in ("open", "high", "low", "close"):
        work[col] = pd.to_numeric(work[col], errors="coerce").astype(np.float64)

    ts_idx = pd.DatetimeIndex(work["timestamp"])
    local_idx = ts_idx.tz_convert(tz_name)
    work["_ts_ns"] = ts_idx.asi8
    work["_local_date"] = local_idx.date
    work["_tod_sec"] = (
        local_idx.hour.to_numpy(dtype=np.int64) * 3600
        + local_idx.minute.to_numpy(dtype=np.int64) * 60
        + local_idx.second.to_numpy(dtype=np.int64)
    )

    bench_df = work.loc[work["ticker"] == benchmark_ticker]
    bench_ts_ns = bench_df["_ts_ns"].to_numpy(dtype=np.int64)
    bench_open = bench_df["open"].to_numpy(dtype=np.float64)
    bench_close = bench_df["close"].to_numpy(dtype=np.float64)

    # Cap forward scan strictly at <= eod_cap_time on the same Istanbul trading day.
    capped = work.loc[work["_tod_sec"] <= eod_cap_sec]
    day_bars: dict[
        tuple[str, date],
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ] = {}
    for (ticker, local_d), grp in capped.groupby(["ticker", "_local_date"], sort=False):
        day_bars[(str(ticker), local_d)] = (
            grp["_ts_ns"].to_numpy(dtype=np.int64),
            grp["_tod_sec"].to_numpy(dtype=np.int64),
            grp["open"].to_numpy(dtype=np.float64),
            grp["high"].to_numpy(dtype=np.float64),
            grp["low"].to_numpy(dtype=np.float64),
            grp["close"].to_numpy(dtype=np.float64),
        )

    return day_bars, bench_ts_ns, bench_open, bench_close


def label_multi_horizon(
    events_df: pd.DataFrame,
    ohlcv_df: pd.DataFrame,
    channel: Literal["intraday", "overnight"],
    cfg: LabelingConfig,
    benchmark_ticker: str = "XU100",
    tz_name: str = "Europe/Istanbul",
) -> pd.DataFrame:
    """Apply pure entry, EOD-capped, ATR%-floored alpha triple-barrier labeling for short and mid horizons."""
    if channel not in ("intraday", "overnight"):
        raise ValueError(f"Unsupported channel: {channel!r}. Expected 'intraday' or 'overnight'.")

    use_decision_ts = (channel == "overnight") or (
        channel == "intraday" and "decision_ts_utc" in events_df.columns
    )
    time_col = "decision_ts_utc" if use_decision_ts else "published_at_utc"
    if len(events_df) == 0:
        return _empty_labeled_frame(events_df)

    required_event_cols = {"ticker", time_col, "atr_pct"}
    missing_cols = required_event_cols - set(events_df.columns)
    if missing_cols:
        raise ValueError(f"events_df missing required columns for {channel}: {sorted(missing_cols)}")

    if len(ohlcv_df) == 0:
        return _empty_labeled_frame(events_df)

    eod_cap_sec = _parse_hhmm_seconds(cfg.eod_cap_time)
    bar_duration_ns = _parse_bar_duration_ns(ohlcv_df)
    day_bars, bench_ts_ns, bench_open, bench_close = _build_ohlcv_lookup(
        ohlcv_df=ohlcv_df,
        benchmark_ticker=benchmark_ticker,
        eod_cap_sec=eod_cap_sec,
        tz_name=tz_name,
    )
    if len(bench_ts_ns) == 0:
        return _empty_labeled_frame(events_df)

    work = events_df.copy()
    work[time_col] = _ensure_utc_ns(work[time_col])
    event_ts_idx = pd.DatetimeIndex(work[time_col])
    event_ts_ns_arr = event_ts_idx.asi8
    event_local_dates = event_ts_idx.tz_convert(tz_name).date
    tickers = work["ticker"].astype(str).tolist()
    atr_pcts = pd.to_numeric(work["atr_pct"], errors="coerce").to_numpy(dtype=np.float64)

    kept_positions: list[int] = []
    out_records: list[dict[str, Any]] = []

    for pos, (ticker, ev_ts_ns, ev_date, atr_val) in enumerate(
        zip(tickers, event_ts_ns_arr, event_local_dates, atr_pcts)
    ):
        if not np.isfinite(atr_val) or atr_val < 0.0:
            continue

        bars = day_bars.get((ticker, ev_date))
        if bars is None:
            continue

        ts_ns, tod_sec, open_arr, high_arr, low_arr, close_arr = bars
        if use_decision_ts:
            entry_idx = int(np.searchsorted(ts_ns, int(ev_ts_ns), side="left"))
            if entry_idx >= len(ts_ns) or int(tod_sec[entry_idx]) >= eod_cap_sec:
                continue
        else:
            entry_idx = int(np.searchsorted(ts_ns, int(ev_ts_ns), side="right"))
            if entry_idx >= len(ts_ns) or int(tod_sec[entry_idx]) >= eod_cap_sec:
                continue

        entry_ts_ns = int(ts_ns[entry_idx])
        b_idx = int(np.searchsorted(bench_ts_ns, entry_ts_ns))
        if b_idx >= len(bench_ts_ns) or int(bench_ts_ns[b_idx]) != entry_ts_ns:
            continue

        entry_price = float(open_arr[entry_idx])
        bench_entry_price = float(bench_open[b_idx])
        bench_entry_close = float(bench_close[b_idx])
        if not (
            np.isfinite(entry_price)
            and entry_price > 0.0
            and np.isfinite(bench_entry_price)
            and bench_entry_price > 0.0
            and np.isfinite(bench_entry_close)
        ):
            continue

        tp_pct = max(
            float(cfg.tp_atr_mult) * float(atr_val),
            float(cfg.tp_atr_mult) * float(cfg.min_barrier_pct),
        )
        sl_pct = max(
            float(cfg.sl_atr_mult) * float(atr_val),
            float(cfg.sl_atr_mult) * float(cfg.min_barrier_pct),
        )

        y_short, end_short_ns, alpha_short = _scan_triple_barrier(
            entry_idx=entry_idx,
            horizon_bars=cfg.short_horizon_bars,
            entry_price=entry_price,
            bench_entry_price=bench_entry_price,
            tp_pct=tp_pct,
            sl_pct=sl_pct,
            bar_duration_ns=bar_duration_ns,
            ts_ns=ts_ns,
            high_arr=high_arr,
            low_arr=low_arr,
            close_arr=close_arr,
            bench_ts_ns=bench_ts_ns,
            bench_close_arr=bench_close,
            bench_entry_close=bench_entry_close,
            label_mode=cfg.label_mode,
            mfe_target_pct=cfg.mfe_target_pct,
            mfe_max_adverse_pct=cfg.mfe_max_adverse_pct,
            directional_min_ret=cfg.directional_min_ret,
        )
        y_mid, end_mid_ns, alpha_mid = _scan_triple_barrier(
            entry_idx=entry_idx,
            horizon_bars=cfg.mid_horizon_bars,
            entry_price=entry_price,
            bench_entry_price=bench_entry_price,
            tp_pct=tp_pct,
            sl_pct=sl_pct,
            bar_duration_ns=bar_duration_ns,
            ts_ns=ts_ns,
            high_arr=high_arr,
            low_arr=low_arr,
            close_arr=close_arr,
            bench_ts_ns=bench_ts_ns,
            bench_close_arr=bench_close,
            bench_entry_close=bench_entry_close,
            label_mode=cfg.label_mode,
            mfe_target_pct=cfg.mfe_target_pct,
            mfe_max_adverse_pct=cfg.mfe_max_adverse_pct,
            directional_min_ret=cfg.directional_min_ret,
        )

        kept_positions.append(pos)
        out_records.append(
            {
                "entry_price": entry_price,
                "bench_entry_price": bench_entry_price,
                "entry_ts_ns": entry_ts_ns,
                "tp_pct": tp_pct,
                "sl_pct": sl_pct,
                "y_short": y_short,
                "label_end_ts_short_ns": end_short_ns,
                "realized_alpha_short": alpha_short,
                "y_mid": y_mid,
                "label_end_ts_mid_ns": end_mid_ns,
                "realized_alpha_mid": alpha_mid,
            }
        )

    if not kept_positions:
        return _empty_labeled_frame(work)

    result = work.iloc[kept_positions].copy().reset_index(drop=True)
    rec_df = pd.DataFrame(out_records)

    result["entry_price"] = rec_df["entry_price"].astype(np.float32)
    result["bench_entry_price"] = rec_df["bench_entry_price"].astype(np.float32)
    result["entry_ts"] = pd.to_datetime(rec_df["entry_ts_ns"], unit="ns", utc=True).dt.as_unit("ns")
    result["tp_pct"] = rec_df["tp_pct"].astype(np.float32)
    result["sl_pct"] = rec_df["sl_pct"].astype(np.float32)

    result["y_short"] = rec_df["y_short"].astype(np.int8)
    result["label_end_ts_short"] = pd.to_datetime(rec_df["label_end_ts_short_ns"], unit="ns", utc=True).dt.as_unit("ns")
    result["realized_alpha_short"] = rec_df["realized_alpha_short"].astype(np.float32)

    result["y_mid"] = rec_df["y_mid"].astype(np.int8)
    result["label_end_ts_mid"] = pd.to_datetime(rec_df["label_end_ts_mid_ns"], unit="ns", utc=True).dt.as_unit("ns")
    result["realized_alpha_mid"] = rec_df["realized_alpha_mid"].astype(np.float32)

    return result


def attach_multiday_swing_labels(
    labeled_df: pd.DataFrame,
    ohlcv_df: pd.DataFrame,
    swing_days: int = 5,
    swing_tp_pct: float = 0.030,
    swing_alpha_min: float = 0.015,
    crash_mae_pct: float = 0.030,
    crash_ret_pct: float = 0.025,
    crash_alpha_pct: float = 0.025,
    benchmark_ticker: str = "XU100",
    tz_name: str = "Europe/Istanbul",
) -> pd.DataFrame:
    """Attach 5-trading-day Swing Alpha (`y_swing_5d`) and Crash/Risk Veto (`y_crash_5d`) labels.

    Aligns Nigripes targets with Kaplan's multi-day swing holding horizon (1-6 trading days)
    and populates `label_end_ts_5d` so Walk-Forward purging prevents any multi-day look-ahead.
    """
    out = labeled_df.copy()
    if len(out) == 0 or len(ohlcv_df) == 0:
        out["y_swing_5d"] = pd.Series(dtype="int8")
        out["y_crash_5d"] = pd.Series(dtype="int8")
        out["label_end_ts_5d"] = pd.Series(pd.DatetimeIndex([], tz="UTC").as_unit("ns"), dtype="datetime64[ns, UTC]")
        out["realized_ret_5d"] = pd.Series(dtype="float32")
        out["realized_alpha_5d"] = pd.Series(dtype="float32")
        return out

    work_ohlcv = ohlcv_df.copy()
    work_ohlcv["timestamp"] = _ensure_utc_ns(work_ohlcv["timestamp"])
    work_ohlcv = work_ohlcv.sort_values(["ticker", "timestamp"], kind="mergesort")
    local_ts = pd.DatetimeIndex(work_ohlcv["timestamp"]).tz_convert(tz_name)
    work_ohlcv["_local_date"] = local_ts.date
    work_ohlcv["_ts_ns"] = pd.DatetimeIndex(work_ohlcv["timestamp"]).asi8

    # Aggregate 5m OHLCV to daily (high, low, close, last_ts_ns) per ticker
    daily = (
        work_ohlcv.groupby(["ticker", "_local_date"], sort=True, as_index=False)
        .agg(
            day_high=("high", "max"),
            day_low=("low", "min"),
            day_close=("close", "last"),
            day_end_ns=("_ts_ns", "max"),
        )
    )

    bench_daily = daily.loc[daily["ticker"] == benchmark_ticker].set_index("_local_date")["day_close"].to_dict()
    ticker_daily: dict[str, tuple[list[date], np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for tk, grp in daily.groupby("ticker", sort=False):
        ticker_daily[str(tk)] = (
            list(grp["_local_date"]),
            grp["day_high"].to_numpy(dtype=np.float64),
            grp["day_low"].to_numpy(dtype=np.float64),
            grp["day_close"].to_numpy(dtype=np.float64),
            grp["day_end_ns"].to_numpy(dtype=np.int64),
        )

    entry_ts_idx = pd.DatetimeIndex(_ensure_utc_ns(out["entry_ts"]))
    entry_dates = entry_ts_idx.tz_convert(tz_name).date
    entry_ns_arr = entry_ts_idx.asi8
    tickers = out["ticker"].astype(str).tolist()
    entry_prices = pd.to_numeric(out["entry_price"], errors="coerce").to_numpy(dtype=np.float64)
    bench_entries = pd.to_numeric(out["bench_entry_price"], errors="coerce").to_numpy(dtype=np.float64)

    n = len(out)
    y_swing = np.zeros(n, dtype=np.int8)
    y_crash = np.zeros(n, dtype=np.int8)
    end_ns = np.array(entry_ns_arr, dtype=np.int64)
    ret_5d = np.full(n, np.nan, dtype=np.float32)
    alpha_5d = np.full(n, np.nan, dtype=np.float32)

    import bisect

    for i in range(n):
        ep = entry_prices[i]
        bep = bench_entries[i]
        if not (np.isfinite(ep) and ep > 0.0 and np.isfinite(bep) and bep > 0.0):
            continue
        td = ticker_daily.get(tickers[i])
        if td is None:
            continue
        dates_list, highs, lows, closes, end_ts_arr = td
        start_pos = bisect.bisect_left(dates_list, entry_dates[i])
        if start_pos >= len(dates_list):
            continue
        end_pos = min(len(dates_list) - 1, start_pos + max(1, int(swing_days)) - 1)

        max_high = float(np.nanmax(highs[start_pos : end_pos + 1]))
        min_low = float(np.nanmin(lows[start_pos : end_pos + 1]))
        final_close = float(closes[end_pos])
        final_date = dates_list[end_pos]
        b_close = float(bench_daily.get(final_date, bep))

        mfe = (max_high - ep) / ep
        mae = (min_low - ep) / ep
        r5 = (final_close - ep) / ep
        b5 = (b_close - bep) / bep
        a5 = r5 - b5

        ret_5d[i] = np.float32(r5)
        alpha_5d[i] = np.float32(a5)
        end_ns[i] = int(end_ts_arr[end_pos])

        # Binary crash risk target: 1 = crash/downside tail, 0 = safe
        if (mae <= -float(crash_mae_pct)) or (r5 <= -float(crash_ret_pct)) or (a5 <= -float(crash_alpha_pct)):
            y_crash[i] = 1
        else:
            y_crash[i] = 0

        # 5D Swing Alpha target: 1 = strong multi-day swing winner, -1 = stopped/lagged, 0 = neutral
        if (mfe >= float(swing_tp_pct)) and (a5 >= float(swing_alpha_min)) and (mae > -float(crash_mae_pct)):
            y_swing[i] = 1
        elif (mae <= -float(crash_mae_pct)) or (a5 <= -float(crash_alpha_pct)):
            y_swing[i] = -1
        else:
            y_swing[i] = 0

    out["y_swing_5d"] = y_swing
    out["y_crash_5d"] = y_crash
    out["label_end_ts_5d"] = pd.to_datetime(end_ns, unit="ns", utc=True).as_unit("ns")
    out["realized_ret_5d"] = ret_5d
    out["realized_alpha_5d"] = alpha_5d
    return out
