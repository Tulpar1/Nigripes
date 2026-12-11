"""Tests for pessimistic BIST backtester (limit lock, same-bar SL, long-only, costs, ablation gate)."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.config_loader import BacktestConfig


def _get_backtest_module():
    return importlib.import_module("pipeline.05_backtest")


def _get_train_module():
    return importlib.import_module("pipeline.04_train_wf")


def _make_day_ohlcv(trading_date: str, tickers: tuple[str, ...] = ("THYAO",)) -> pd.DataFrame:
    local_times = pd.date_range(
        f"{trading_date} 10:00:00",
        f"{trading_date} 17:55:00",
        freq="5min",
        tz="Europe/Istanbul",
    )
    utc_times = local_times.tz_convert("UTC").as_unit("ns")
    rows = []
    for ticker in tickers:
        for ts in utc_times:
            rows.append(
                {
                    "timestamp": ts,
                    "ticker": ticker,
                    "open": np.float32(100.0),
                    "high": np.float32(100.0),
                    "low": np.float32(100.0),
                    "close": np.float32(100.0),
                    "volume": np.float32(1000.0),
                    "interval": "5m",
                }
            )
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.as_unit("ns")
    return df


def _set_bar(
    ohlcv_df: pd.DataFrame,
    ticker: str,
    ts_istanbul: str,
    *,
    open_: float | None = None,
    high: float | None = None,
    low: float | None = None,
    close: float | None = None,
) -> None:
    ts_utc = pd.Timestamp(ts_istanbul, tz="Europe/Istanbul").tz_convert("UTC")
    mask = (ohlcv_df["ticker"] == ticker) & (ohlcv_df["timestamp"] == ts_utc)
    assert mask.sum() == 1
    if open_ is not None:
        ohlcv_df.loc[mask, "open"] = np.float32(open_)
    if high is not None:
        ohlcv_df.loc[mask, "high"] = np.float32(high)
    if low is not None:
        ohlcv_df.loc[mask, "low"] = np.float32(low)
    if close is not None:
        ohlcv_df.loc[mask, "close"] = np.float32(close)


def test_ablation_limit_lock_and_same_bar_sl(tmp_path: Path):
    """Verify limit lock skip, same-bar SL priority, long-only enforcement, round-trip costs, and ablation gate."""
    bt = _get_backtest_module()
    tr = _get_train_module()

    ohlcv = pd.concat(
        [
            _make_day_ohlcv("2024-03-04"),
            _make_day_ohlcv("2024-03-05"),
            _make_day_ohlcv("2024-03-06"),
        ],
        ignore_index=True,
    )

    # Trade 1 (2024-03-04 10:30): Limit-lock at +9.8% vs prev_close (109.8 vs 100.0) -> skipped!
    ts1 = pd.Timestamp("2024-03-04 10:30:00", tz="Europe/Istanbul").tz_convert("UTC")
    _set_bar(ohlcv, "THYAO", "2024-03-04 10:30:00", open_=109.8, high=110.0, low=109.5, close=109.8)

    # Trade 2 (2024-03-04 11:00): Same-bar collision (high >= 102.0 TP AND low <= 99.0 SL) -> MUST exit at SL!
    ts2 = pd.Timestamp("2024-03-04 11:00:00", tz="Europe/Istanbul").tz_convert("UTC")
    _set_bar(ohlcv, "THYAO", "2024-03-04 11:05:00", open_=100.0, high=103.0, low=98.5, close=102.5)

    # Trade 3 (2024-03-05 10:30): Strong bearish signal p_down=0.95 -> MUST NOT open short when allow_short=False!
    ts3 = pd.Timestamp("2024-03-05 10:30:00", tz="Europe/Istanbul").tz_convert("UTC")

    # Trade 4 (2024-03-06 10:30): Clean TP hit at +2.0% -> net_return = +0.02 - 0.005 = +0.015
    ts4 = pd.Timestamp("2024-03-06 10:30:00", tz="Europe/Istanbul").tz_convert("UTC")
    _set_bar(ohlcv, "THYAO", "2024-03-06 10:35:00", open_=100.0, high=102.5, low=99.8, close=102.0)

    oof_df = pd.DataFrame(
        [
            {
                "row_idx": 0,
                "fold_id": 0,
                "ticker": "THYAO",
                "entry_ts": ts1,
                "entry_price": 109.8,
                "tp_pct": 0.02,
                "sl_pct": 0.01,
                "prev_close": 100.0,
                "y_true": 1,
                "p_down": 0.05,
                "p_neutral": 0.15,
                "p_up": 0.80,
            },
            {
                "row_idx": 1,
                "fold_id": 0,
                "ticker": "THYAO",
                "entry_ts": ts2,
                "entry_price": 100.0,
                "tp_pct": 0.02,
                "sl_pct": 0.01,
                "prev_close": 100.0,
                "y_true": 1,
                "p_down": 0.05,
                "p_neutral": 0.15,
                "p_up": 0.80,
            },
            {
                "row_idx": 2,
                "fold_id": 0,
                "ticker": "THYAO",
                "entry_ts": ts3,
                "entry_price": 100.0,
                "tp_pct": 0.02,
                "sl_pct": 0.01,
                "prev_close": 100.0,
                "y_true": -1,
                "p_down": 0.95,
                "p_neutral": 0.03,
                "p_up": 0.02,
            },
            {
                "row_idx": 3,
                "fold_id": 1,
                "ticker": "THYAO",
                "entry_ts": ts4,
                "entry_price": 100.0,
                "tp_pct": 0.02,
                "sl_pct": 0.01,
                "prev_close": 100.0,
                "y_true": 1,
                "p_down": 0.05,
                "p_neutral": 0.10,
                "p_up": 0.85,
            },
        ]
    )

    cfg = BacktestConfig(
        one_way_cost_bps=25,
        min_confidence_tau=0.65,
        limit_lock_pct=0.095,
        allow_short=False,
        max_concurrent_positions=5,
        pessimistic_same_bar_sl=True,
        min_profit_factor_gate=1.25,
    )

    metrics, trades_df = bt.simulate_head_backtest(
        oof_df=oof_df,
        ohlcv_df=ohlcv,
        horizon_bars=6,
        cfg=cfg,
    )

    # (a) Limit-lock at +9.8% skipped
    assert metrics.n_missed_limit_lock == 1
    assert metrics.n_signals == 3  # rows 0, 1, 3 pass long signal rule; row 2 ignored
    assert metrics.n_trades == 2   # rows 1 and 3 executed; row 0 missed_fill

    # (c) allow_short=False -> no short trades
    executed = trades_df[trades_df["status"] == "filled"]
    assert len(executed) == 2
    assert (executed["side"] == "long").all()
    assert 2 not in set(executed["row_idx"].tolist())

    # (b) Same-bar SL/TP collision -> exits at SL (-0.01) minus 0.005 cost = -0.015
    t_collision = executed[executed["row_idx"] == 1].iloc[0]
    assert t_collision["exit_reason"] == "sl"
    assert np.isclose(t_collision["gross_return"], -0.01, atol=1e-6)
    assert np.isclose(t_collision["net_return"], -0.015, atol=1e-6)

    # (d) Clean TP hit -> +0.02 minus 0.005 round-trip cost = +0.015
    t_tp = executed[executed["row_idx"] == 3].iloc[0]
    assert t_tp["exit_reason"] == "tp"
    assert np.isclose(t_tp["gross_return"], 0.02, atol=1e-6)
    assert np.isclose(t_tp["net_return"], 0.015, atol=1e-6)

    # (e) 3-way ablation backtest & Go/No-Go gate evaluation
    # Construct tech_only (worse: takes the SL trade only), nlp_macro_only (mixed), full_hybrid (wins both folds)
    ts5 = pd.Timestamp("2024-03-05 11:00:00", tz="Europe/Istanbul").tz_convert("UTC")
    _set_bar(ohlcv, "THYAO", "2024-03-05 11:05:00", open_=100.0, high=102.5, low=99.8, close=102.0)

    oof_tech = oof_df.iloc[[1]].copy()  # only SL loss
    oof_nlp = oof_df.iloc[[1, 3]].copy()  # 1 loss, 1 win (PF = 1.0)
    oof_full = pd.DataFrame(
        [
            {
                "row_idx": 10,
                "fold_id": 0,
                "ticker": "THYAO",
                "entry_ts": ts5,
                "entry_price": 100.0,
                "tp_pct": 0.02,
                "sl_pct": 0.01,
                "prev_close": 100.0,
                "y_true": 1,
                "p_down": 0.05,
                "p_neutral": 0.10,
                "p_up": 0.85,
            },
            {
                "row_idx": 11,
                "fold_id": 1,
                "ticker": "THYAO",
                "entry_ts": ts4,
                "entry_price": 100.0,
                "tp_pct": 0.02,
                "sl_pct": 0.01,
                "prev_close": 100.0,
                "y_true": 1,
                "p_down": 0.05,
                "p_neutral": 0.10,
                "p_up": 0.85,
            },
        ]
    )

    ablation_inputs = {
        "tech_only": tr.WalkForwardResult("tech_only", oof_tech, {}),
        "nlp_macro_only": tr.WalkForwardResult("nlp_macro_only", oof_nlp, {}),
        "full_hybrid": tr.WalkForwardResult("full_hybrid", oof_full, {}),
    }
    report = bt.run_ablation_backtest(
        ablation_results=ablation_inputs,
        ohlcv_df=ohlcv,
        horizon_bars=6,
        cfg=cfg,
    )
    assert set(report.results.keys()) == {"tech_only", "nlp_macro_only", "full_hybrid"}
    assert report.gate_passed is True
    assert len(report.gate_reasons) >= 1

    json_path, md_path = bt.save_ablation_report(report, tmp_path)
    assert json_path.exists() and md_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "tech_only" in md_text and "nlp_macro_only" in md_text and "full_hybrid" in md_text


def test_entry_bar_sl_breach_and_next_day_skip():
    """Verify entry bar itself is scanned for SL breach, and missing same-day bar skips trade."""
    bt = _get_backtest_module()

    ohlcv = pd.concat(
        [_make_day_ohlcv("2024-03-04"), _make_day_ohlcv("2024-03-05")],
        ignore_index=True,
    )

    # Breach SL on the EXACT entry bar (10:30) while next bar (10:35) rockets to TP
    ts_entry = pd.Timestamp("2024-03-04 10:30:00", tz="Europe/Istanbul").tz_convert("UTC")
    _set_bar(ohlcv, "THYAO", "2024-03-04 10:30:00", open_=100.0, high=100.5, low=98.5, close=99.5)
    _set_bar(ohlcv, "THYAO", "2024-03-04 10:35:00", open_=100.0, high=105.0, low=100.0, close=104.0)

    # Signal after market close (18:00) on 2024-03-04 -> start_pos lands on 2024-03-05 -> MUST be skipped
    ts_after_close = pd.Timestamp("2024-03-04 18:00:00", tz="Europe/Istanbul").tz_convert("UTC")

    oof_df = pd.DataFrame(
        [
            {
                "row_idx": 0,
                "fold_id": 0,
                "ticker": "THYAO",
                "entry_ts": ts_entry,
                "entry_price": 100.0,
                "tp_pct": 0.02,
                "sl_pct": 0.01,
                "prev_close": 100.0,
                "y_true": -1,
                "p_down": 0.05,
                "p_neutral": 0.10,
                "p_up": 0.85,
            },
            {
                "row_idx": 1,
                "fold_id": 0,
                "ticker": "THYAO",
                "entry_ts": ts_after_close,
                "entry_price": 100.0,
                "tp_pct": 0.02,
                "sl_pct": 0.01,
                "prev_close": 100.0,
                "y_true": 1,
                "p_down": 0.05,
                "p_neutral": 0.10,
                "p_up": 0.85,
            },
        ]
    )

    cfg = BacktestConfig(
        one_way_cost_bps=25,
        min_confidence_tau=0.65,
        limit_lock_pct=0.095,
        allow_short=False,
        pessimistic_same_bar_sl=True,
    )

    metrics, trades_df = bt.simulate_head_backtest(oof_df=oof_df, ohlcv_df=ohlcv, horizon_bars=6, cfg=cfg)
    assert metrics.n_trades == 1
    row0 = trades_df.iloc[0]
    assert row0["row_idx"] == 0
    assert row0["exit_reason"] == "sl"
    assert row0["exit_ts"] == ts_entry
    assert np.isclose(row0["gross_return"], -0.01, atol=1e-6)
    assert np.isclose(row0["net_return"], -0.015, atol=1e-6)

