"""Unit tests for zero-shot BIST100 News -> Sector -> Company macro router."""

from __future__ import annotations

import pandas as pd

from pipeline.sector_router import (
    SECTOR_FEATURE_COLS,
    build_sector_context_grid,
    load_sector_registry,
    merge_sector_context,
    score_macro_news_for_sectors,
)


def test_registry_loads_all_15_sectors() -> None:
    reg = load_sector_registry()
    assert len(reg.sectors) == 15
    assert len(reg.ticker_to_sector) >= 100
    assert reg.ticker_to_sector["THYAO"] == "HAVACILIK_ULASIM"
    assert reg.ticker_to_sector["BANVT"] == "GIDA_ICECEK_TARIM"
    assert reg.ticker_to_sector["EREGL"] == "DEMIR_CELIK_METAL"
    assert reg.ticker_to_sector["AKBNK"] == "BANKACILIK_FINANS"


def test_banvit_china_poultry_routing() -> None:
    reg = load_sector_registry()
    hits = score_macro_news_for_sectors(
        title="Çin, Türkiye'den kanatlı eti ithalatına izin verdi",
        body="Uzun süredir devam eden yasak kalktı ve Türk kanatlı sektörü için ihracat izni onaylandı.",
        zs_fin_diff=0.35,
        registry=reg,
    )
    sec_map = {h["sector"]: h for h in hits}
    assert "GIDA_ICECEK_TARIM" in sec_map
    assert "BANVT" in sec_map["GIDA_ICECEK_TARIM"]["tickers"]
    assert sec_map["GIDA_ICECEK_TARIM"]["shock_score"] > 1.0


def test_brent_oil_surge_dual_sector_polarity() -> None:
    reg = load_sector_registry()
    hits = score_macro_news_for_sectors(
        title="Brent petrol sıçradı, rafineri marjı yükseldi",
        body="OPEC kesintisi sonrası petrol yükseldi ve dizel rafineri marjı yükseldi.",
        zs_fin_diff=0.0,
        registry=reg,
    )
    sec_map = {h["sector"]: h for h in hits}
    assert "HAVACILIK_ULASIM" in sec_map
    assert "RAFINERI_KIMYA_GUBRE" in sec_map
    # Oil spike hurts airlines, helps refiners!
    assert sec_map["HAVACILIK_ULASIM"]["direction_score"] < 0.0
    assert sec_map["RAFINERI_KIMYA_GUBRE"]["direction_score"] > 0.0


def test_causal_sector_grid_and_merge_no_lookahead() -> None:
    reg = load_sector_registry()
    macro_df = pd.DataFrame(
        [
            {
                "published_at_utc": pd.Timestamp("2025-05-05 08:03:00+00:00"),
                "title": "AB çelik kotası düşürüldü",
                "body": "Avrupa Birliği çelik kotası düşürülerek yeni tarife uygulandı.",
                "zs_fin_diff": -0.4,
            }
        ]
    )
    grid = build_sector_context_grid(macro_df, registry=reg, window_minutes=240)
    assert len(grid) > 0

    events = pd.DataFrame(
        [
            # Strictly BEFORE macro news (08:03 -> ceiled to 08:05): must be 0.0 (no look-ahead!)
            {"ticker": "EREGL", "decision_ts_utc": pd.Timestamp("2025-05-05 08:00:00+00:00")},
            # Strictly AFTER macro news (08:10): must see negative steel shock!
            {"ticker": "EREGL", "decision_ts_utc": pd.Timestamp("2025-05-05 08:10:00+00:00")},
            # Unrelated sector (AKBNK) at 08:10: must remain 0.0!
            {"ticker": "AKBNK", "decision_ts_utc": pd.Timestamp("2025-05-05 08:10:00+00:00")},
            # After 240m window expires (13:00): must decay back to 0.0!
            {"ticker": "EREGL", "decision_ts_utc": pd.Timestamp("2025-05-05 13:00:00+00:00")},
        ]
    )
    merged = merge_sector_context(events, grid, left_time_col="decision_ts_utc", registry=reg)
    for col in SECTOR_FEATURE_COLS:
        assert col in merged.columns
    assert merged["sector_macro_shock_240m"].iloc[0] == 0.0
    assert merged["sector_macro_shock_240m"].iloc[1] < -0.5
    assert merged["sector_macro_shock_240m"].iloc[2] == 0.0
    assert merged["sector_macro_shock_240m"].iloc[3] == 0.0
