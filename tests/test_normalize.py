import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _get_normalize_module():
    return importlib.import_module("pipeline.00_normalize")


def test_master_news_schema_and_disclosure_regex():
    norm = _get_normalize_module()

    df = pd.DataFrame(
        {
            "news_id": [1, 2, 3, 4, 5, 6, 7],
            "published_at_utc+3": [
                "2024-05-10 13:05:00",
                "2024-05-10 10:00:00+03:00",
                "2024-05-10 11:30:00",
                "2024-05-10 12:15:00",
                "2024-05-10 14:00:00",
                "2024-05-10 15:45:00",
                "2024-05-10 09:30:00",
            ],
            "has_exact_time": [True] * 7,
            "source": ["kap", "kap", "kap", "kap", "kap", "kap", "reuters"],
            "language": ["tr", "tr", "tr", "tr", "tr", "tr", "en"],
            "title": [
                "2024 1. Çeyrek Finansal Rapor Bildirimi",
                "Yeni İş İlişkisi Hakkında Açıklama",
                "Kar Payı Dağıtım İşlemlerine İlişkin Bildirim (Temettü)",
                "Bedelsiz Sermaye Artırımı SPK Başvurusu",
                "Özel Durum Açıklaması (Genel)",
                "Şirket Genel Bilgi Formu Güncellemesi",
                "Turkish central bank holds policy rate steady",
            ],
            "body": ["body"] * 7,
            "scope": ["TICKER", "TICKER", "TICKER", "TICKER", "TICKER", "TICKER", "TR_MACRO"],
            "tickers": [["GARAN"], ["ASELS"], ["TUPRS"], ["THYAO"], ["AKBNK"], ["EREGL"], []],
        }
    )

    out = norm.validate_news_contract(df)

    assert "published_at_utc" in out.columns
    assert str(out["published_at_utc"].dtype) == "datetime64[ns, UTC]"
    # Sorted chronologically; earliest row was 09:30+03:00 -> 06:30 UTC
    assert out["published_at_utc"].is_monotonic_increasing
    assert out.iloc[0]["news_id"] == 7
    assert out.iloc[0]["published_at_utc"] == pd.Timestamp("2024-05-10 06:30:00", tz="UTC")
    # 10:00+03:00 -> 07:00 UTC
    row_2 = out.loc[out["news_id"] == 2].iloc[0]
    assert row_2["published_at_utc"] == pd.Timestamp("2024-05-10 07:00:00", tz="UTC")

    expected_classes = {
        1: "FINANSAL_RAPOR",
        2: "YENI_IS",
        3: "TEMETTU",
        4: "SERMAYE",
        5: "ODA_GENEL",
        6: "DIGER_KAP",
        7: "NON_KAP",
    }
    actual_classes = dict(zip(out["news_id"], out["disclosureClass"]))
    assert actual_classes == expected_classes

    # Missing required column must raise ValueError
    bad_df = df.drop(columns=["tickers"])
    with pytest.raises(ValueError, match="tickers"):
        norm.validate_news_contract(bad_df)


def test_mvp_filters_out_global_macro():
    norm = _get_normalize_module()

    df = pd.DataFrame(
        {
            "news_id": [10, 20, 30],
            "published_at_utc": pd.to_datetime(
                [
                    "2024-05-10 07:00:00Z",
                    "2024-05-10 08:00:00Z",
                    "2024-05-10 09:00:00Z",
                ]
            ),
            "has_exact_time": [True, True, True],
            "source": ["kap", "aa", "bloomberg"],
            "language": ["tr", "tr", "en"],
            "title": ["Finansal Rapor", "Enflasyon Verisi", "Fed Rate Decision"],
            "body": ["b1", "b2", "b3"],
            "scope": ["TICKER", "TR_MACRO", "GLOBAL_MACRO"],
            "tickers": [["THYAO"], [], []],
        }
    )

    mvp_df = norm.validate_news_contract(df, include_global_macro=False)
    assert list(mvp_df["scope"]) == ["TICKER", "TR_MACRO"]

    full_df = norm.validate_news_contract(df, include_global_macro=True)
    assert list(full_df["scope"]) == ["TICKER", "TR_MACRO", "GLOBAL_MACRO"]


def test_ohlcv_utc_float32_schema():
    norm = _get_normalize_module()

    df = pd.DataFrame(
        {
            "timestamp": [
                "2024-05-10 10:10:00",
                "2024-05-10 10:05:00",
                "2024-05-10 10:05:00",
                "2024-05-10 10:05:00",
            ],
            "ticker": ["THYAO", "GARAN", "THYAO", "THYAO"],
            "open": [100.0, 50.0, 99.0, 99.5],
            "high": [101.0, 51.0, 100.0, 100.5],
            "low": [99.5, 49.5, 98.5, 99.0],
            "close": [100.5, 50.5, 99.5, 100.0],
            "volume": [10000, 20000, 15000, 16000],
        }
    )

    out = norm.normalize_ohlcv(df, interval="5m", tz_source="Europe/Istanbul")

    assert str(out["timestamp"].dtype) == "datetime64[ns, UTC]"
    for col in ("open", "high", "low", "close", "volume"):
        assert out[col].dtype == np.float32

    assert "interval" in out.columns
    assert (out["interval"].astype(str) == "5m").all()

    # Duplicate (THYAO, 10:05) should keep last (close == 100.0), sorted by (ticker, timestamp)
    assert len(out) == 3
    assert list(out["ticker"]) == ["GARAN", "THYAO", "THYAO"]
    assert out.iloc[0]["timestamp"] == pd.Timestamp("2024-05-10 07:05:00", tz="UTC")
    assert out.iloc[1]["timestamp"] == pd.Timestamp("2024-05-10 07:05:00", tz="UTC")
    assert out.iloc[1]["close"] == np.float32(100.0)
    assert out.iloc[2]["timestamp"] == pd.Timestamp("2024-05-10 07:10:00", tz="UTC")


def test_config_loads_defaults():
    from pipeline.config_loader import load_config

    cfg = load_config(Path("config/pipeline.yaml"))
    assert cfg.nlp.max_body_chars == 1000
    assert cfg.training.embargo_hours == 24
    assert cfg.backtest.limit_lock_pct == 0.095
    assert cfg.backtest.allow_short is False
    assert cfg.routing.overnight_regime == "post_open_1005"


def test_non_nanosecond_parquet_timestamps():
    norm = _get_normalize_module()

    df_us = pd.DataFrame(
        {
            "timestamp": pd.Series(
                pd.to_datetime(["2024-05-10 10:05:00", "2024-05-10 10:10:00"]).as_unit("us")
            ),
            "ticker": ["THYAO", "THYAO"],
            "open": [100.0, 101.0],
            "high": [101.0, 102.0],
            "low": [99.0, 100.0],
            "close": [100.5, 101.5],
            "volume": [1000, 2000],
        }
    )
    out_us = norm.normalize_ohlcv(df_us)
    assert str(out_us["timestamp"].dtype) == "datetime64[ns, UTC]"
    assert out_us.iloc[0]["timestamp"] == pd.Timestamp("2024-05-10 07:05:00", tz="UTC")

    df_ms_tz = pd.DataFrame(
        {
            "news_id": [1],
            "published_at_utc+3": pd.Series(
                pd.to_datetime(["2024-05-10 13:05:00"])
                .as_unit("ms")
                .tz_localize("Europe/Istanbul")
            ),
            "has_exact_time": [True],
            "source": ["kap"],
            "language": ["tr"],
            "title": ["Yeni İş İlişkisi"],
            "body": ["body"],
            "scope": ["TICKER"],
            "tickers": [["THYAO"]],
        }
    )
    out_ms_tz = norm.validate_news_contract(df_ms_tz)
    assert str(out_ms_tz["published_at_utc"].dtype) == "datetime64[ns, UTC]"
    assert out_ms_tz.iloc[0]["published_at_utc"] == pd.Timestamp("2024-05-10 10:05:00", tz="UTC")


def test_empty_and_all_nat_timestamps():
    norm = _get_normalize_module()

    empty_ohlcv = pd.DataFrame(
        {
            "timestamp": pd.Series([], dtype="object"),
            "ticker": pd.Series([], dtype="object"),
            "open": pd.Series([], dtype="float64"),
            "high": pd.Series([], dtype="float64"),
            "low": pd.Series([], dtype="float64"),
            "close": pd.Series([], dtype="float64"),
            "volume": pd.Series([], dtype="float64"),
        }
    )
    out_empty = norm.normalize_ohlcv(empty_ohlcv)
    assert len(out_empty) == 0
    assert str(out_empty["timestamp"].dtype) == "datetime64[ns, UTC]"

    all_nat_news = pd.DataFrame(
        {
            "news_id": [1, 2],
            "published_at_utc+3": pd.Series([pd.NaT, None], dtype="object"),
            "has_exact_time": [False, False],
            "source": ["kap", "aa"],
            "language": ["tr", "tr"],
            "title": ["Haber 1", "Haber 2"],
            "body": ["b1", "b2"],
            "scope": ["TICKER", "TR_MACRO"],
            "tickers": [["THYAO"], []],
        }
    )
    out_nat = norm.validate_news_contract(all_nat_news)
    assert str(out_nat["published_at_utc"].dtype) == "datetime64[ns, UTC]"
    assert out_nat["published_at_utc"].isna().all()


def test_derive_kap_disclosure_class_handles_na_and_nan():
    norm = _get_normalize_module()

    assert norm.derive_kap_disclosure_class("Finansal Rapor", pd.NA) == "NON_KAP"
    assert norm.derive_kap_disclosure_class("Finansal Rapor", np.nan) == "NON_KAP"
    assert norm.derive_kap_disclosure_class(pd.NA, "kap") == "DIGER_KAP"
    assert norm.derive_kap_disclosure_class(np.nan, "kap") == "DIGER_KAP"

    df = pd.DataFrame(
        {
            "news_id": [1, 2, 3],
            "published_at_utc": pd.to_datetime(
                ["2024-05-10 07:00:00Z", "2024-05-10 08:00:00Z", "2024-05-10 09:00:00Z"]
            ),
            "has_exact_time": [True, True, True],
            "source": pd.Series(["kap", pd.NA, "kap"], dtype="string[pyarrow]"),
            "language": ["tr", "tr", "tr"],
            "title": pd.Series([pd.NA, "Yeni İş İlişkisi", "Temettü Ödemesi"], dtype="string[pyarrow]"),
            "body": ["b1", "b2", "b3"],
            "scope": ["TICKER", "TICKER", "TICKER"],
            "tickers": [["THYAO"], ["ASELS"], ["TUPRS"]],
        }
    )
    out = norm.validate_news_contract(df)
    assert list(out["disclosureClass"]) == ["DIGER_KAP", "NON_KAP", "TEMETTU"]

