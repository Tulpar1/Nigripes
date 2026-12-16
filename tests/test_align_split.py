import importlib

import numpy as np
import pandas as pd
import pytest

from pipeline.config_loader import RoutingConfig


def _get_align_module():
    return importlib.import_module("pipeline.02_align_split")


def _make_ohlcv_days(
    trading_dates: list[str],
    tickers: tuple[str, ...] = ("THYAO", "XU100"),
    base_prices: dict[str, float] | None = None,
    day_open_overrides: dict[tuple[str, str], tuple[float, float, float]] | None = None,
) -> pd.DataFrame:
    """Create synthetic 5-minute OHLCV bars (10:00..17:55 Europe/Istanbul) for given trading dates."""
    prices = base_prices or {"THYAO": 100.0, "XU100": 10000.0}
    overrides = day_open_overrides or {}
    rows = []
    for d_idx, d_str in enumerate(trading_dates):
        # 10:00 to 17:55 inclusive in 5-min steps (96 bars/day)
        local_times = pd.date_range(
            f"{d_str} 10:00:00",
            f"{d_str} 17:55:00",
            freq="5min",
            tz="Europe/Istanbul",
        )
        utc_times = local_times.tz_convert("UTC").as_unit("ns")
        for ticker in tickers:
            base = prices.get(ticker, 100.0) * (1.0 + 0.001 * d_idx)
            for b_idx, ts_utc in enumerate(utc_times):
                o = base + 0.01 * b_idx
                c = o + 0.05
                vol = 1000.0 + 10.0 * (b_idx % 5)
                if b_idx == 0 and (d_str, ticker) in overrides:
                    o, c, vol = overrides[(d_str, ticker)]
                h = max(o, c) + 0.10
                l = min(o, c) - 0.10
                rows.append(
                    {
                        "timestamp": ts_utc,
                        "ticker": ticker,
                        "open": np.float32(o),
                        "high": np.float32(h),
                        "low": np.float32(l),
                        "close": np.float32(c),
                        "volume": np.float32(vol),
                        "interval": "5m",
                    }
                )
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.as_unit("ns")
    return df


def _make_event_row(
    news_id: str,
    ticker: str,
    ts_istanbul: str,
    source: str = "kap",
    disclosure_class: str = "YENI_IS",
    zs_diff: float = 0.4,
    emb_val: float = 1.0,
) -> dict:
    ts_utc = pd.Timestamp(ts_istanbul, tz="Europe/Istanbul").tz_convert("UTC")
    return {
        "news_id": news_id,
        "ticker": ticker,
        "published_at_utc": ts_utc,
        "source": source,
        "disclosureClass": disclosure_class,
        "ticker_count": np.int32(1),
        "embedding": np.array([emb_val, 0.0, 0.0, 0.0], dtype=np.float32),
        "zs_fin_pos": np.float32(max(zs_diff, 0.0)),
        "zs_fin_neg": np.float32(max(-zs_diff, 0.0)),
        "zs_fin_diff": np.float32(zs_diff),
    }


def test_overnight_regime_and_zscore_no_leak():
    mod = _get_align_module()

    # Build 12 days of macro news (TR_MACRO) at 11:00 Istanbul each day.
    macro_rows_base = []
    for day in range(1, 13):
        ts_utc = pd.Timestamp(f"2025-01-{day:02d} 11:00:00", tz="Europe/Istanbul").tz_convert("UTC")
        macro_rows_base.append(
            {
                "news_id": f"m_{day}",
                "published_at_utc": ts_utc,
                "macro_scope": "TR_MACRO",
                "embedding": np.ones(4, dtype=np.float32),
                "zs_fin_pos": np.float32(0.5),
                "zs_fin_neg": np.float32(0.1),
                "zs_fin_diff": np.float32(0.1 * (day % 3)),
            }
        )
    macro_df_base = pd.DataFrame(macro_rows_base)

    # Perturbed macro stream: inject massive spike AFTER day 10 11:05 Istanbul.
    spike_rows = []
    for k in range(25):
        ts_utc = pd.Timestamp(f"2025-01-11 11:{k:02d}:00", tz="Europe/Istanbul").tz_convert("UTC")
        spike_rows.append(
            {
                "news_id": f"spike_{k}",
                "published_at_utc": ts_utc,
                "macro_scope": "TR_MACRO",
                "embedding": np.ones(4, dtype=np.float32),
                "zs_fin_pos": np.float32(0.9),
                "zs_fin_neg": np.float32(0.0),
                "zs_fin_diff": np.float32(0.9),
            }
        )
    macro_df_perturbed = pd.concat([macro_df_base, pd.DataFrame(spike_rows)], ignore_index=True)

    cfg_post = RoutingConfig(
        overnight_regime="post_open_1005",
        zscore_window_days=30,
        zscore_min_periods_days=3,
        warmup_days=0,
    )
    grid_base = mod.build_macro_context_grid(macro_df_base, cfg_post)
    grid_pert = mod.build_macro_context_grid(macro_df_perturbed, cfg_post)

    # (b) Perturbing future macro news AFTER t must NOT change tr_macro_vol_zscore at t.
    t_check = pd.Timestamp("2025-01-10 11:00:00", tz="Europe/Istanbul").tz_convert("UTC")
    z_base = float(grid_base.loc[grid_base["timestamp"] == t_check, "tr_macro_vol_zscore"].iloc[0])
    z_pert = float(grid_pert.loc[grid_pert["timestamp"] == t_check, "tr_macro_vol_zscore"].iloc[0])
    assert np.isfinite(z_base)
    assert z_base == pytest.approx(z_pert, abs=1e-6)

    # (a) Regime lock: pre_open_0955 vs post_open_1005.
    trading_dates = ["2025-01-09", "2025-01-10"]
    # On 2025-01-09, THYAO last bar (b_idx=95) has close = 100.0 + 0.01*95 + 0.05 = 101.00.
    # On 2025-01-10, override first 5m bar (10:00) open=106.05 (+5% gap), close=107.1105 (+1% first_5m_ret).
    prev_close_expected = 100.0 + 0.01 * 95 + 0.05
    first_open = prev_close_expected * 1.05
    first_close = first_open * 1.01
    ohlcv_df = _make_ohlcv_days(
        trading_dates,
        day_open_overrides={("2025-01-10", "THYAO"): (first_open, first_close, 5000.0)},
    )
    tech_df = mod.compute_technical_context(ohlcv_df, benchmark_ticker="XU100", cfg=cfg_post)
    events_df = pd.DataFrame(
        [_make_event_row("ov_1", "THYAO", "2025-01-09 19:30:00")]
    )

    _, overnight_post = mod.route_and_align(events_df, grid_base, tech_df, ohlcv_df, cfg_post)
    assert len(overnight_post) == 1
    assert "opening_gap_ratio" in overnight_post.columns
    assert "first_5m_ret" in overnight_post.columns
    assert "first_5m_vol_ratio" in overnight_post.columns
    assert float(overnight_post["opening_gap_ratio"].iloc[0]) == pytest.approx(0.05, rel=1e-4)
    assert float(overnight_post["first_5m_ret"].iloc[0]) == pytest.approx(0.01, rel=1e-4)

    cfg_pre = RoutingConfig(
        overnight_regime="pre_open_0955",
        zscore_window_days=30,
        zscore_min_periods_days=3,
        warmup_days=0,
    )
    _, overnight_pre = mod.route_and_align(events_df, grid_base, tech_df, ohlcv_df, cfg_pre)
    assert len(overnight_pre) == 1
    assert "opening_gap_ratio" not in overnight_pre.columns
    assert "first_5m_ret" not in overnight_pre.columns
    assert "first_5m_vol_ratio" not in overnight_pre.columns


def test_zscore_diurnal_and_weekend_news_per_hour():
    mod = _get_align_module()

    # (a) Diurnal block stratification: every day for 12 days, morning (10:05..12:25) consistently
    # has steady macro news flow (1 every 15m -> count_60m == 4 across all morning bars), while
    # night/off-hours has 0 macro news. Normal morning volume on day 11 must have zscore ~ 0
    # (not artificially high because of quiet off-hours).
    macro_rows = []
    for day in range(1, 13):
        ts_range = pd.date_range(
            f"2025-01-{day:02d} 09:15:00",
            f"2025-01-{day:02d} 12:30:00",
            freq="15min",
            tz="Europe/Istanbul",
        ).tz_convert("UTC")
        for k, ts_utc in enumerate(ts_range):
            macro_rows.append(
                {
                    "news_id": f"m_{day}_{k}",
                    "published_at_utc": ts_utc,
                    "macro_scope": "TR_MACRO",
                    "embedding": np.ones(4, dtype=np.float32),
                    "zs_fin_pos": np.float32(0.3),
                    "zs_fin_neg": np.float32(0.1),
                    "zs_fin_diff": np.float32(0.2),
                }
            )
    macro_df = pd.DataFrame(macro_rows)
    cfg = RoutingConfig(
        overnight_regime="post_open_1005",
        zscore_window_days=30,
        zscore_min_periods_days=3,
        warmup_days=0,
    )
    grid = mod.build_macro_context_grid(macro_df, cfg)
    t_morning = pd.Timestamp("2025-01-11 10:30:00", tz="Europe/Istanbul").tz_convert("UTC")
    z_morning = float(grid.loc[grid["timestamp"] == t_morning, "tr_macro_vol_zscore"].iloc[0])
    assert np.isfinite(z_morning)
    assert abs(z_morning) < 0.5

    # (b) Weekend (64h) with 4x news count vs weekday night (16h) has EXACT SAME overnight_news_per_hour
    # and overnight_vol_zscore ~ 0.
    # Trading dates: 2 full weeks Mon-Fri + Monday of week 3 (11 trading dates).
    trading_dates = [
        "2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09", "2025-01-10",
        "2025-01-13", "2025-01-14", "2025-01-15", "2025-01-16", "2025-01-17",
        "2025-01-20",
    ]
    ohlcv_df = _make_ohlcv_days(trading_dates)
    tech_df = mod.compute_technical_context(ohlcv_df, benchmark_ticker="XU100", cfg=cfg)

    events = []
    # Weekday nights (16h): 1 news each -> 1/16 = 0.0625 news/hr
    weekday_prev_dates = [
        "2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09",
        "2025-01-13", "2025-01-14", "2025-01-15", "2025-01-16",
    ]
    for idx, d in enumerate(weekday_prev_dates):
        events.append(_make_event_row(f"wk_{idx}", "THYAO", f"{d} 20:00:00"))

    # First weekend (Fri 2025-01-10 -> Mon 2025-01-13, 64h): 4 news -> 4/64 = 0.0625 news/hr
    for k, ts in enumerate(
        [
            "2025-01-10 19:00:00",
            "2025-01-11 12:00:00",
            "2025-01-12 15:00:00",
            "2025-01-13 08:30:00",
        ]
    ):
        events.append(_make_event_row(f"we1_{k}", "THYAO", ts))

    # Second weekend (Fri 2025-01-17 -> Mon 2025-01-20, 64h): 4 news -> 4/64 = 0.0625 news/hr
    for k, ts in enumerate(
        [
            "2025-01-17 19:00:00",
            "2025-01-18 12:00:00",
            "2025-01-19 15:00:00",
            "2025-01-20 08:30:00",
        ]
    ):
        events.append(_make_event_row(f"we2_{k}", "THYAO", ts))

    events_df = pd.DataFrame(events)
    _, overnight_df = mod.route_and_align(events_df, grid, tech_df, ohlcv_df, cfg)

    mon_row = overnight_df.loc[
        overnight_df["decision_ts_utc"]
        == pd.Timestamp("2025-01-20 10:05:00", tz="Europe/Istanbul").tz_convert("UTC")
    ].iloc[0]
    tue_row = overnight_df.loc[
        overnight_df["decision_ts_utc"]
        == pd.Timestamp("2025-01-14 10:05:00", tz="Europe/Istanbul").tz_convert("UTC")
    ].iloc[0]

    assert float(mon_row["overnight_duration_hours"]) == pytest.approx(64.0, abs=1e-4)
    assert float(tue_row["overnight_duration_hours"]) == pytest.approx(16.0, abs=1e-4)
    assert float(mon_row["overnight_news_per_hour"]) == pytest.approx(
        float(tue_row["overnight_news_per_hour"]), rel=1e-5
    )
    assert abs(float(mon_row["overnight_vol_zscore"])) < 1e-3


def test_macro_backward_asof_only():
    mod = _get_align_module()

    # Macro news ONLY at 11:02 Istanbul (ceils to 11:05 bar) and 10:00 Istanbul (10:00 bar).
    macro_df = pd.DataFrame(
        [
            {
                "news_id": "m_early",
                "published_at_utc": pd.Timestamp("2025-01-10 10:00:00", tz="Europe/Istanbul").tz_convert("UTC"),
                "macro_scope": "TR_MACRO",
                "embedding": np.ones(4, dtype=np.float32),
                "zs_fin_pos": np.float32(0.1),
                "zs_fin_neg": np.float32(0.0),
                "zs_fin_diff": np.float32(0.1),
            },
            {
                "news_id": "m_future",
                "published_at_utc": pd.Timestamp("2025-01-10 11:02:00", tz="Europe/Istanbul").tz_convert("UTC"),
                "macro_scope": "TR_MACRO",
                "embedding": np.ones(4, dtype=np.float32),
                "zs_fin_pos": np.float32(0.9),
                "zs_fin_neg": np.float32(0.0),
                "zs_fin_diff": np.float32(0.9),
            },
        ]
    )
    cfg = RoutingConfig(warmup_days=0, zscore_min_periods_days=1)
    grid = mod.build_macro_context_grid(macro_df, cfg)

    ohlcv_df = _make_ohlcv_days(["2025-01-09", "2025-01-10"])
    tech_df = mod.compute_technical_context(ohlcv_df, benchmark_ticker="XU100", cfg=cfg)

    # Event at 11:01 Istanbul must NOT see the 11:02 macro news (which lands in 11:05 bar).
    events_df = pd.DataFrame(
        [
            _make_event_row("ev_before", "THYAO", "2025-01-10 11:01:00"),
            _make_event_row("ev_after", "THYAO", "2025-01-10 11:06:00"),
        ]
    )
    intraday_df, _ = mod.route_and_align(events_df, grid, tech_df, ohlcv_df, cfg)
    assert len(intraday_df) == 2

    row_before = intraday_df.loc[intraday_df["news_id"] == "ev_before"].iloc[0]
    row_after = intraday_df.loc[intraday_df["news_id"] == "ev_after"].iloc[0]

    # At 11:01, the 11:02 news must NOT be included (count_60m == 0, since 10:00 is > 60m old or 0 news in (10:00, 11:00]).
    assert float(row_before["tr_macro_count_60m"]) == pytest.approx(0.0, abs=1e-5)
    # At 11:06, the 11:02 news (bucket 11:05) IS visible.
    assert float(row_after["tr_macro_count_60m"]) == pytest.approx(1.0, abs=1e-5)
    assert float(row_after["tr_macro_zs_fin_diff_60m"]) == pytest.approx(0.9, abs=1e-5)


def test_overnight_weekend_rollup():
    mod = _get_align_module()

    trading_dates = ["2025-01-10", "2025-01-13"]  # Friday and Monday
    ohlcv_df = _make_ohlcv_days(trading_dates)
    macro_df = pd.DataFrame(
        [
            {
                "news_id": "m1",
                "published_at_utc": pd.Timestamp("2025-01-10 10:00:00", tz="Europe/Istanbul").tz_convert("UTC"),
                "macro_scope": "TR_MACRO",
                "embedding": np.ones(4, dtype=np.float32),
                "zs_fin_pos": np.float32(0.2),
                "zs_fin_neg": np.float32(0.0),
                "zs_fin_diff": np.float32(0.2),
            }
        ]
    )
    cfg_no_warmup = RoutingConfig(warmup_days=0, zscore_min_periods_days=1)
    grid = mod.build_macro_context_grid(macro_df, cfg_no_warmup)
    tech_df = mod.compute_technical_context(ohlcv_df, benchmark_ticker="XU100", cfg=cfg_no_warmup)

    events_df = pd.DataFrame(
        [
            _make_event_row("fri_eve", "THYAO", "2025-01-10 19:00:00", source="reuters", disclosure_class="NON_KAP", zs_diff=0.2),
            _make_event_row("sat_aft", "THYAO", "2025-01-11 14:00:00", source="kap", disclosure_class="YENI_IS", zs_diff=0.8),
            _make_event_row("mon_morn", "THYAO", "2025-01-13 08:30:00", source="aa", disclosure_class="NON_KAP", zs_diff=0.5),
        ]
    )

    intraday_df, overnight_df = mod.route_and_align(events_df, grid, tech_df, ohlcv_df, cfg_no_warmup)
    assert len(intraday_df) == 0
    assert len(overnight_df) == 1
    row = overnight_df.iloc[0]
    assert int(row["overnight_news_count"]) == 3
    assert row["source"] == "kap"
    assert row["disclosureClass"] == "YENI_IS"
    assert row["decision_ts_utc"] == pd.Timestamp("2025-01-13 10:05:00", tz="Europe/Istanbul").tz_convert("UTC")

    # Warm-up filtering drops rows within the first `warmup_days` of data.
    cfg_warmup = RoutingConfig(warmup_days=30, zscore_min_periods_days=1)
    _, overnight_warm = mod.route_and_align(events_df, grid, tech_df, ohlcv_df, cfg_warmup)
    assert len(overnight_warm) == 0


def test_missing_benchmark_bar_handled():
    mod = _get_align_module()

    ohlcv_df = _make_ohlcv_days(["2025-01-09", "2025-01-10"])
    missing_ts = pd.Timestamp("2025-01-10 11:00:00", tz="Europe/Istanbul").tz_convert("UTC")
    # Remove the XU100 bar at missing_ts while keeping THYAO's bar.
    ohlcv_dropped = ohlcv_df.loc[
        ~((ohlcv_df["ticker"] == "XU100") & (ohlcv_df["timestamp"] == missing_ts))
    ].reset_index(drop=True)

    cfg = RoutingConfig(warmup_days=0)
    tech_df = mod.compute_technical_context(ohlcv_dropped, benchmark_ticker="XU100", cfg=cfg)

    thyao_tech = tech_df.loc[tech_df["ticker"] == "THYAO"]
    # The bar at missing_ts must be cleanly excluded rather than producing NaN rel_strength_15m.
    assert missing_ts not in set(thyao_tech["timestamp"])
    # For bars after initial 3-bar ret_15m lookback, rel_strength_15m must be finite (no silent NaNs).
    after_init = thyao_tech.iloc[3:]
    assert after_init["rel_strength_15m"].notna().all()
    assert after_init["atr_pct"].dtype == np.float32


def test_sparse_ticker_overnight_zscore_and_null_macro_scope():
    mod = _get_align_module()

    # Null macro_scope rows must be filtered before string conversion (no "nan_" prefix).
    macro_df = pd.DataFrame(
        [
            {
                "news_id": "m_valid",
                "published_at_utc": pd.Timestamp("2025-01-06 10:00:00", tz="Europe/Istanbul").tz_convert("UTC"),
                "macro_scope": "TR_MACRO",
                "embedding": np.ones(4, dtype=np.float32),
                "zs_fin_pos": np.float32(0.2),
                "zs_fin_neg": np.float32(0.0),
                "zs_fin_diff": np.float32(0.2),
            },
            {
                "news_id": "m_null",
                "published_at_utc": pd.Timestamp("2025-01-06 10:05:00", tz="Europe/Istanbul").tz_convert("UTC"),
                "macro_scope": None,
                "embedding": np.ones(4, dtype=np.float32),
                "zs_fin_pos": np.float32(0.5),
                "zs_fin_neg": np.float32(0.0),
                "zs_fin_diff": np.float32(0.5),
            },
        ]
    )
    cfg = RoutingConfig(
        overnight_regime="post_open_1005",
        zscore_window_days=30,
        zscore_min_periods_days=7,
        warmup_days=0,
    )
    grid = mod.build_macro_context_grid(macro_df, cfg)
    assert not any(col.startswith("nan_") for col in grid.columns)
    assert "tr_macro_count_60m" in grid.columns

    # Sparse ticker: only 2 overnight news events across 11 trading days (< 7 event nights),
    # yet 9 quiet prior trading nights exist -> must produce a finite positive overnight_vol_zscore.
    trading_dates = [
        "2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09", "2025-01-10",
        "2025-01-13", "2025-01-14", "2025-01-15", "2025-01-16", "2025-01-17",
        "2025-01-20",
    ]
    ohlcv_df = _make_ohlcv_days(trading_dates)
    tech_df = mod.compute_technical_context(ohlcv_df, benchmark_ticker="XU100", cfg=cfg)

    events_df = pd.DataFrame(
        [
            _make_event_row("sp_1", "THYAO", "2025-01-08 20:00:00"),
            _make_event_row("sp_2", "THYAO", "2025-01-17 20:00:00"),
        ]
    )
    _, overnight_df = mod.route_and_align(events_df, grid, tech_df, ohlcv_df, cfg)
    assert len(overnight_df) == 2

    late_row = overnight_df.loc[
        overnight_df["decision_ts_utc"]
        == pd.Timestamp("2025-01-20 10:05:00", tz="Europe/Istanbul").tz_convert("UTC")
    ].iloc[0]
    assert np.isfinite(float(late_row["overnight_vol_zscore"]))
    assert float(late_row["overnight_vol_zscore"]) > 0.0

