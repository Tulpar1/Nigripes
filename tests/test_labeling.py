import importlib

import numpy as np
import pandas as pd
import pytest

from pipeline.config_loader import LabelingConfig


def _get_labeling_module():
    return importlib.import_module("pipeline.03_labeling")


def _make_day_ohlcv(
    trading_dates: list[str],
    tickers: tuple[str, ...] = ("THYAO", "XU100"),
    base_prices: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Create flat synthetic 5-min OHLCV bars from 10:00 to 17:55 Europe/Istanbul."""
    prices = base_prices or {"THYAO": 100.0, "XU100": 10000.0}
    rows = []
    for d_str in trading_dates:
        local_times = pd.date_range(
            f"{d_str} 10:00:00",
            f"{d_str} 17:55:00",
            freq="5min",
            tz="Europe/Istanbul",
        )
        utc_times = local_times.tz_convert("UTC").as_unit("ns")
        for ticker in tickers:
            p = float(prices[ticker])
            for ts_utc in utc_times:
                rows.append(
                    {
                        "timestamp": ts_utc,
                        "ticker": ticker,
                        "open": np.float32(p),
                        "high": np.float32(p),
                        "low": np.float32(p),
                        "close": np.float32(p),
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
    assert mask.any(), f"Missing bar for {ticker} at {ts_istanbul}"
    if open_ is not None:
        ohlcv_df.loc[mask, "open"] = np.float32(open_)
    if high is not None:
        ohlcv_df.loc[mask, "high"] = np.float32(high)
    if low is not None:
        ohlcv_df.loc[mask, "low"] = np.float32(low)
    if close is not None:
        ohlcv_df.loc[mask, "close"] = np.float32(close)


def test_atr_pct_eod_cap_and_pure_entry():
    mod = _get_labeling_module()
    cfg = LabelingConfig(
        short_horizon_bars=3,
        mid_horizon_bars=48,
        tp_atr_mult=1.5,
        sl_atr_mult=1.0,
        min_barrier_pct=0.008,
        eod_cap_time="17:55",
    )

    # 1. Two stocks at 10 TL and 300 TL with identical atr_pct=0.01 and +1.6% move vs 0% benchmark.
    # 3. Intraday news at 10:02:00 enters strictly at next_bar (10:05) open (not 10:00 news bar close).
    ohlcv = _make_day_ohlcv(
        ["2025-01-02", "2025-01-03"],
        tickers=("CHEAP", "EXPENSIVE", "CAPSTK", "XU100"),
        base_prices={"CHEAP": 10.0, "EXPENSIVE": 300.0, "CAPSTK": 100.0, "XU100": 10000.0},
    )

    # Give news bar (10:00) a different close vs 10:05 open to verify pure next_bar.open entry.
    _set_bar(ohlcv, "CHEAP", "2025-01-02 10:00:00", close=12.0)
    _set_bar(ohlcv, "CHEAP", "2025-01-02 10:05:00", open_=10.0, high=10.05, low=9.98, close=10.02)
    _set_bar(ohlcv, "CHEAP", "2025-01-02 10:10:00", open_=10.02, high=10.16, low=10.0, close=10.16)  # +1.6%

    _set_bar(ohlcv, "EXPENSIVE", "2025-01-02 10:00:00", close=350.0)
    _set_bar(ohlcv, "EXPENSIVE", "2025-01-02 10:05:00", open_=300.0, high=301.0, low=299.5, close=300.5)
    _set_bar(ohlcv, "EXPENSIVE", "2025-01-02 10:10:00", open_=300.5, high=304.8, low=300.0, close=304.8)  # +1.6%

    # 2. Intraday event at 15:30 with mid_horizon_bars=48 (4h) MUST cap strictly at 17:55 same day,
    # ignoring a huge +20% gap on the next morning 2025-01-03 10:00.
    next_morning_mask = (ohlcv["ticker"] == "CAPSTK") & (
        ohlcv["timestamp"] >= pd.Timestamp("2025-01-03 10:00:00", tz="Europe/Istanbul").tz_convert("UTC")
    )
    ohlcv.loc[next_morning_mask, ["open", "high", "low", "close"]] = np.float32(120.0)

    events = pd.DataFrame(
        [
            {
                "news_id": "n1",
                "ticker": "CHEAP",
                "published_at_utc": pd.Timestamp("2025-01-02 10:02:00", tz="Europe/Istanbul").tz_convert("UTC"),
                "atr_pct": np.float32(0.01),
            },
            {
                "news_id": "n2",
                "ticker": "EXPENSIVE",
                "published_at_utc": pd.Timestamp("2025-01-02 10:02:00", tz="Europe/Istanbul").tz_convert("UTC"),
                "atr_pct": np.float32(0.01),
            },
            {
                "news_id": "n3",
                "ticker": "CAPSTK",
                "published_at_utc": pd.Timestamp("2025-01-02 15:30:00", tz="Europe/Istanbul").tz_convert("UTC"),
                "atr_pct": np.float32(0.01),
            },
        ]
    )

    out = mod.label_multi_horizon(events, ohlcv, channel="intraday", cfg=cfg)
    assert len(out) == 3

    r_cheap = out.loc[out["news_id"] == "n1"].iloc[0]
    r_exp = out.loc[out["news_id"] == "n2"].iloc[0]
    r_cap = out.loc[out["news_id"] == "n3"].iloc[0]

    # Pure entry at 10:05 open (not 10:00 close, zero slippage)
    assert r_cheap["entry_price"] == pytest.approx(10.0, rel=1e-6)
    assert r_exp["entry_price"] == pytest.approx(300.0, rel=1e-6)
    assert r_cheap["entry_ts"] == pd.Timestamp("2025-01-02 10:05:00", tz="Europe/Istanbul").tz_convert("UTC")

    # Unit consistency across 10 TL and 300 TL
    assert r_cheap["tp_pct"] == pytest.approx(r_exp["tp_pct"], rel=1e-6)
    assert r_cheap["sl_pct"] == pytest.approx(r_exp["sl_pct"], rel=1e-6)
    assert r_cheap["tp_pct"] == pytest.approx(0.015, rel=1e-6)
    assert r_cheap["sl_pct"] == pytest.approx(0.010, rel=1e-6)
    assert r_cheap["y_short"] == 1
    assert r_exp["y_short"] == 1

    # EOD cap check for 15:30 event (entry at 15:35, capped at 17:55 same day -> label_end_ts_mid <= 18:00 local)
    assert r_cap["entry_ts"] == pd.Timestamp("2025-01-02 15:35:00", tz="Europe/Istanbul").tz_convert("UTC")
    end_local = r_cap["label_end_ts_mid"].tz_convert("Europe/Istanbul")
    assert end_local.date() == pd.Timestamp("2025-01-02").date()
    assert end_local <= pd.Timestamp("2025-01-02 18:00:00", tz="Europe/Istanbul")
    assert r_cap["y_mid"] == 0
    assert r_cap["realized_alpha_mid"] == pytest.approx(0.0, abs=1e-6)


def test_min_barrier_floor_applied():
    mod = _get_labeling_module()
    cfg = LabelingConfig(
        short_horizon_bars=3,
        mid_horizon_bars=12,
        tp_atr_mult=1.5,
        sl_atr_mult=1.0,
        min_barrier_pct=0.008,
        eod_cap_time="17:55",
    )

    ohlcv = _make_day_ohlcv(["2025-01-02"], tickers=("THYAO", "XU100"))
    # +0.5% move (100.0 -> 100.5) is above unfloored 0.003 but below floored 0.008
    _set_bar(ohlcv, "THYAO", "2025-01-02 10:10:00", high=100.5, close=100.5)

    events = pd.DataFrame(
        [
            {
                "news_id": "n_floor",
                "ticker": "THYAO",
                "published_at_utc": pd.Timestamp("2025-01-02 10:02:00", tz="Europe/Istanbul").tz_convert("UTC"),
                "atr_pct": np.float32(0.002),
            }
        ]
    )

    out = mod.label_multi_horizon(events, ohlcv, channel="intraday", cfg=cfg)
    assert len(out) == 1
    row = out.iloc[0]
    # Asymmetric floor preserves tp_atr_mult : sl_atr_mult R:R ratio (1.5*0.008=0.012 vs 1.0*0.008=0.008)
    assert row["tp_pct"] == pytest.approx(0.012, rel=1e-6)
    assert row["sl_pct"] == pytest.approx(0.008, rel=1e-6)
    assert row["y_short"] == 0
    assert row["y_mid"] == 0


def test_absolute_label_mode_ignores_benchmark_drag():
    mod = _get_labeling_module()
    cfg = LabelingConfig(
        short_horizon_bars=3,
        mid_horizon_bars=12,
        tp_atr_mult=2.0,
        sl_atr_mult=1.0,
        min_barrier_pct=0.010,
        eod_cap_time="17:55",
        label_mode="absolute",
    )

    ohlcv = _make_day_ohlcv(
        ["2025-01-02"],
        tickers=("ABS_UP", "ABS_DOWN", "XU100"),
        base_prices={"ABS_UP": 100.0, "ABS_DOWN": 100.0, "XU100": 10000.0},
    )
    # Stock rises +2.5% AND XU100 rises +2.5%: alpha=0%, but absolute=+2.5% >= tp_pct (2.0%) -> y_short == +1
    _set_bar(ohlcv, "ABS_UP", "2025-01-02 10:10:00", open_=100.5, high=102.5, low=100.0, close=102.5)
    _set_bar(ohlcv, "XU100", "2025-01-02 10:10:00", open_=10050.0, high=10250.0, low=10000.0, close=10250.0)

    # Stock drops -1.2% while XU100 drops -4.0%: alpha=+2.8%, but absolute=-1.2% <= -sl_pct (-1.0%) -> y_short == -1
    _set_bar(ohlcv, "ABS_DOWN", "2025-01-02 11:10:00", open_=99.5, high=99.8, low=98.8, close=98.8)
    _set_bar(ohlcv, "XU100", "2025-01-02 11:10:00", open_=9900.0, high=9900.0, low=9600.0, close=9600.0)

    events = pd.DataFrame(
        [
            {
                "news_id": "abs_up",
                "ticker": "ABS_UP",
                "published_at_utc": pd.Timestamp("2025-01-02 10:02:00", tz="Europe/Istanbul").tz_convert("UTC"),
                "atr_pct": np.float32(0.003),
            },
            {
                "news_id": "abs_down",
                "ticker": "ABS_DOWN",
                "published_at_utc": pd.Timestamp("2025-01-02 11:02:00", tz="Europe/Istanbul").tz_convert("UTC"),
                "atr_pct": np.float32(0.003),
            },
        ]
    )

    out = mod.label_multi_horizon(events, ohlcv, channel="intraday", cfg=cfg)
    assert len(out) == 2
    r_up = out.loc[out["news_id"] == "abs_up"].iloc[0]
    r_dn = out.loc[out["news_id"] == "abs_down"].iloc[0]
    assert r_up["tp_pct"] == pytest.approx(0.020, rel=1e-6)
    assert r_up["sl_pct"] == pytest.approx(0.010, rel=1e-6)
    assert r_up["y_short"] == 1
    assert r_dn["y_short"] == -1


def test_alpha_strips_benchmark_move():
    mod = _get_labeling_module()
    cfg = LabelingConfig(
        short_horizon_bars=3,
        mid_horizon_bars=12,
        tp_atr_mult=1.5,
        sl_atr_mult=1.0,
        min_barrier_pct=0.008,
        eod_cap_time="17:55",
    )

    ohlcv = _make_day_ohlcv(
        ["2025-01-02"],
        tickers=("BETA_UP", "FLAT_REL", "XU100"),
        base_prices={"BETA_UP": 100.0, "FLAT_REL": 100.0, "XU100": 10000.0},
    )

    # Case A (10:05 entry): both BETA_UP and XU100 rise +2.0% -> alpha = 0% -> y_short == 0
    _set_bar(ohlcv, "BETA_UP", "2025-01-02 10:10:00", open_=102.0, high=102.0, low=102.0, close=102.0)
    _set_bar(ohlcv, "XU100", "2025-01-02 10:10:00", open_=10200.0, high=10200.0, low=10200.0, close=10200.0)

    # Case B (11:05 entry): FLAT_REL stays flat 0% while XU100 drops -2.5% -> alpha = +2.5% -> y_short == +1
    _set_bar(ohlcv, "XU100", "2025-01-02 11:10:00", low=9750.0, close=9750.0)

    events = pd.DataFrame(
        [
            {
                "news_id": "case_a",
                "ticker": "BETA_UP",
                "published_at_utc": pd.Timestamp("2025-01-02 10:02:00", tz="Europe/Istanbul").tz_convert("UTC"),
                "atr_pct": np.float32(0.01),
            },
            {
                "news_id": "case_b",
                "ticker": "FLAT_REL",
                "published_at_utc": pd.Timestamp("2025-01-02 11:02:00", tz="Europe/Istanbul").tz_convert("UTC"),
                "atr_pct": np.float32(0.01),
            },
        ]
    )

    out = mod.label_multi_horizon(events, ohlcv, channel="intraday", cfg=cfg)
    assert len(out) == 2

    row_a = out.loc[out["news_id"] == "case_a"].iloc[0]
    row_b = out.loc[out["news_id"] == "case_b"].iloc[0]

    assert row_a["y_short"] == 0
    assert row_b["y_short"] == 1
    assert row_b["realized_alpha_short"] == pytest.approx(0.025, abs=1e-5)


def test_overnight_entry_respects_decision_ts():
    mod = _get_labeling_module()
    cfg = LabelingConfig(
        short_horizon_bars=3,
        mid_horizon_bars=12,
        tp_atr_mult=1.5,
        sl_atr_mult=1.0,
        min_barrier_pct=0.008,
        eod_cap_time="17:55",
    )

    ohlcv = _make_day_ohlcv(["2025-01-03"], tickers=("THYAO", "XU100"))
    # Set 10:00 open to 90.0 and 10:05 open to 105.0 to distinguish them clearly.
    _set_bar(ohlcv, "THYAO", "2025-01-03 10:00:00", open_=90.0, high=91.0, low=89.0, close=90.5)
    _set_bar(ohlcv, "THYAO", "2025-01-03 10:05:00", open_=105.0, high=105.0, low=104.8, close=105.0)
    _set_bar(ohlcv, "THYAO", "2025-01-03 10:10:00", open_=105.0, high=107.0, low=105.0, close=107.0)  # +1.90% vs 105

    events = pd.DataFrame(
        [
            {
                "news_id": "ov1",
                "ticker": "THYAO",
                "decision_ts_utc": pd.Timestamp("2025-01-03 10:05:00", tz="Europe/Istanbul").tz_convert("UTC"),
                "atr_pct": np.float32(0.01),
            }
        ]
    )

    out = mod.label_multi_horizon(events, ohlcv, channel="overnight", cfg=cfg)
    assert len(out) == 1
    row = out.iloc[0]
    assert row["entry_price"] == pytest.approx(105.0, rel=1e-6)
    assert row["entry_ts"] == pd.Timestamp("2025-01-03 10:05:00", tz="Europe/Istanbul").tz_convert("UTC")
    assert row["y_short"] == 1


def test_same_bar_both_barriers_hit_and_missing_bars_dropped():
    mod = _get_labeling_module()
    cfg = LabelingConfig(
        short_horizon_bars=3,
        mid_horizon_bars=12,
        tp_atr_mult=1.5,
        sl_atr_mult=1.0,
        min_barrier_pct=0.008,
        eod_cap_time="17:55",
    )

    ohlcv = _make_day_ohlcv(
        ["2025-01-02"],
        tickers=("VOLATILE", "XU100"),
        base_prices={"VOLATILE": 100.0, "XU100": 10000.0},
    )
    # At 10:10 bar, both upper (+2.0% >= +1.5%) and lower (-1.5% <= -1.0%) barriers hit -> ambiguous 0.
    _set_bar(ohlcv, "VOLATILE", "2025-01-02 10:10:00", open_=100.0, high=102.0, low=98.5, close=100.2)

    events = pd.DataFrame(
        [
            {
                "news_id": "both_hit",
                "ticker": "VOLATILE",
                "published_at_utc": pd.Timestamp("2025-01-02 10:02:00", tz="Europe/Istanbul").tz_convert("UTC"),
                "atr_pct": np.float32(0.01),
            },
            {
                "news_id": "missing_ticker",
                "ticker": "UNKNOWN",
                "published_at_utc": pd.Timestamp("2025-01-02 10:02:00", tz="Europe/Istanbul").tz_convert("UTC"),
                "atr_pct": np.float32(0.01),
            },
        ]
    )

    out = mod.label_multi_horizon(events, ohlcv, channel="intraday", cfg=cfg)
    assert len(out) == 1
    row = out.iloc[0]
    assert row["news_id"] == "both_hit"
    assert row["y_short"] == 0
    assert row["y_short"].dtype == np.int8
    assert row["y_mid"].dtype == np.int8
    assert row["label_end_ts_short"] == pd.Timestamp("2025-01-02 10:15:00", tz="Europe/Istanbul").tz_convert("UTC")


def test_lower_barrier_labels_minus_one():
    mod = _get_labeling_module()
    cfg = LabelingConfig(
        short_horizon_bars=3,
        mid_horizon_bars=12,
        tp_atr_mult=1.5,
        sl_atr_mult=1.0,
        min_barrier_pct=0.008,
        eod_cap_time="17:55",
    )

    ohlcv = _make_day_ohlcv(
        ["2025-01-02"],
        tickers=("DROPSTK", "XU100"),
        base_prices={"DROPSTK": 100.0, "XU100": 10000.0},
    )
    # Stock drops -1.2% on 10:10 bar (<= -sl_pct = -0.010) while XU100 stays flat -> y_short == -1 and y_mid == -1.
    _set_bar(ohlcv, "DROPSTK", "2025-01-02 10:10:00", open_=99.8, high=99.9, low=98.8, close=98.8)

    events = pd.DataFrame(
        [
            {
                "news_id": "drop1",
                "ticker": "DROPSTK",
                "published_at_utc": pd.Timestamp("2025-01-02 10:02:00", tz="Europe/Istanbul").tz_convert("UTC"),
                "atr_pct": np.float32(0.01),
            }
        ]
    )

    out = mod.label_multi_horizon(events, ohlcv, channel="intraday", cfg=cfg)
    assert len(out) == 1
    row = out.iloc[0]
    expected_end_ts = pd.Timestamp("2025-01-02 10:15:00", tz="Europe/Istanbul").tz_convert("UTC")
    assert row["y_short"] == -1
    assert row["y_mid"] == -1
    assert row["label_end_ts_short"] == expected_end_ts
    assert row["label_end_ts_mid"] == expected_end_ts
    assert row["realized_alpha_short"] == pytest.approx(-0.012, abs=1e-5)
    assert row["realized_alpha_mid"] == pytest.approx(-0.012, abs=1e-5)

