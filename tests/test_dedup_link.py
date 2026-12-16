import importlib

import numpy as np
import pandas as pd

from pipeline.config_loader import DedupConfig


def _get_dedup_module():
    return importlib.import_module("pipeline.01_dedup_link")


def _unit_vec_with_cosine(base: np.ndarray, target_cos: float) -> np.ndarray:
    """Return a unit float32 vector having exact cosine similarity `target_cos` with `base`."""
    base_norm = base / np.linalg.norm(base)
    orth = np.zeros_like(base_norm)
    orth[1] = 1.0
    if abs(np.dot(base_norm, orth)) > 0.9:
        orth = np.zeros_like(base_norm)
        orth[2] = 1.0
    orth = orth - np.dot(orth, base_norm) * base_norm
    orth = orth / np.linalg.norm(orth)
    vec = target_cos * base_norm + np.sqrt(max(0.0, 1.0 - target_cos**2)) * orth
    return vec.astype(np.float32)


def test_kap_different_tickers_not_deduped():
    mod = _get_dedup_module()

    base = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    near_identical = _unit_vec_with_cosine(base, 0.99)

    events_df = pd.DataFrame(
        [
            {
                "news_id": "kap_thyao",
                "published_at_utc": pd.Timestamp("2025-02-10T10:00:00Z"),
                "source": "kap",
                "language": "tr",
                "title": "Yeni Is Iliskisi",
                "body": "Sirketimiz yeni siparis almistir.",
                "scope": "TICKER",
                "ticker": "THYAO",
                "ticker_count": np.int32(1),
                "disclosureClass": "YENI_IS",
            },
            {
                "news_id": "kap_asels",
                "published_at_utc": pd.Timestamp("2025-02-10T11:00:00Z"),
                "source": "kap",
                "language": "tr",
                "title": "Yeni Is Iliskisi",
                "body": "Sirketimiz yeni siparis almistir.",
                "scope": "TICKER",
                "ticker": "ASELS",
                "ticker_count": np.int32(1),
                "disclosureClass": "YENI_IS",
            },
        ]
    )
    embeddings_map = {
        "kap_thyao": base,
        "kap_asels": near_identical,
    }

    result = mod.deduplicate_events_by_ticker(
        events_df,
        embeddings_map,
        window_hours=24,
        threshold=0.85,
        preserve_kap_source=True,
    )

    assert len(result) == 2
    assert set(result["news_id"]) == {"kap_thyao", "kap_asels"}
    assert set(result["ticker"]) == {"THYAO", "ASELS"}


def test_kap_preserved_over_earlier_telegram():
    mod = _get_dedup_module()

    base = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    dup_vec = _unit_vec_with_cosine(base, 0.95)

    events_df = pd.DataFrame(
        [
            {
                "news_id": "tg_1",
                "published_at_utc": pd.Timestamp("2025-02-10T10:10:00Z"),
                "source": "tg_bloomberg",
                "language": "tr",
                "title": "THYAO yeni is aldi iddiasi",
                "body": "Kisa telegram ozeti.",
                "scope": "TICKER",
                "ticker": "THYAO",
                "ticker_count": np.int32(1),
                "disclosureClass": "OTHER",
            },
            {
                "news_id": "kap_1",
                "published_at_utc": pd.Timestamp("2025-02-10T10:11:00Z"),
                "source": "kap",
                "language": "tr",
                "title": "THYAO Resmi KAP Bildirimi",
                "body": "Sirketimiz 50M USD tutarinda yeni is iliskisi imzalamistir.",
                "scope": "TICKER",
                "ticker": "THYAO",
                "ticker_count": np.int32(1),
                "disclosureClass": "YENI_IS",
            },
        ]
    )
    embeddings_map = {
        "tg_1": base,
        "kap_1": dup_vec,
    }

    result = mod.deduplicate_events_by_ticker(
        events_df,
        embeddings_map,
        window_hours=24,
        threshold=0.85,
        preserve_kap_source=True,
    )

    assert len(result) == 1
    row = result.iloc[0]
    assert row["published_at_utc"] == pd.Timestamp("2025-02-10T10:10:00Z")
    assert row["source"] == "kap"
    assert row["disclosureClass"] == "YENI_IS"
    assert row["title"] == "THYAO Resmi KAP Bildirimi"
    assert "50M USD" in row["body"]
    assert bool(row["has_kap_confirmation"]) is True


def test_multi_ticker_filter_and_macro_asof():
    mod = _get_dedup_module()

    news_df = pd.DataFrame(
        [
            {
                "news_id": "ev_2",
                "published_at_utc": pd.Timestamp("2025-02-10T09:00:00Z"),
                "source": "kap",
                "language": "tr",
                "title": "Ikili ortaklik",
                "body": "Detaylar",
                "scope": "TICKER",
                "tickers": ["THYAO", "TAVHL"],
                "disclosureClass": "YENI_IS",
            },
            {
                "news_id": "multi_4",
                "published_at_utc": pd.Timestamp("2025-02-10T09:05:00Z"),
                "source": "tg_matriks",
                "language": "tr",
                "title": "Bankacilik raporu",
                "body": "4 banka hissesi analizi",
                "scope": "TICKER",
                "tickers": np.array(["AKBNK", "GARAN", "ISCTR", "YKBNK"]),
                "disclosureClass": "OTHER",
            },
            {
                "news_id": "macro_tr",
                "published_at_utc": pd.Timestamp("2025-02-10T09:10:00Z"),
                "source": "tg_bloomberg",
                "language": "tr",
                "title": "TCMB faiz karari",
                "body": "Merkez bankasi aciklamasi",
                "scope": "TR_MACRO",
                "tickers": [],
                "disclosureClass": "OTHER",
            },
            {
                "news_id": "empty_ticker_scope",
                "published_at_utc": pd.Timestamp("2025-02-10T09:15:00Z"),
                "source": "tg_bloomberg",
                "language": "tr",
                "title": "Borsa genel",
                "body": "Hisse kodu yok",
                "scope": "TICKER",
                "tickers": None,
                "disclosureClass": "OTHER",
            },
        ]
    )

    events_ticker_df, macro_stream_df = mod.split_event_and_macro(
        news_df, max_tickers_per_event=3
    )

    assert len(events_ticker_df) == 2
    assert set(events_ticker_df["news_id"]) == {"ev_2"}
    assert list(events_ticker_df["ticker"]) == ["THYAO", "TAVHL"]
    assert (events_ticker_df["ticker_count"] == 2).all()
    assert events_ticker_df["ticker_count"].dtype == np.int32

    assert set(macro_stream_df["news_id"]) == {"multi_4", "macro_tr", "empty_ticker_scope"}
    assert "multi_4" not in set(events_ticker_df["news_id"])
    multi_row = macro_stream_df.loc[macro_stream_df["news_id"] == "multi_4"].iloc[0]
    assert multi_row["macro_scope"] == "TR_MACRO"
    tr_row = macro_stream_df.loc[macro_stream_df["news_id"] == "macro_tr"].iloc[0]
    assert tr_row["macro_scope"] == "TR_MACRO"


def test_macro_global_dedup_24h():
    mod = _get_dedup_module()

    base = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    dup_2h = _unit_vec_with_cosine(base, 0.92)
    same_26h = base.copy()

    macro_df = pd.DataFrame(
        [
            {
                "news_id": "m1",
                "published_at_utc": pd.Timestamp("2025-02-10T08:00:00Z"),
                "source": "tg_bloomberg",
                "macro_scope": "TR_MACRO",
                "title": "Enflasyon verisi",
                "body": "TUIK ocak enflasyonu aciklandi.",
            },
            {
                "news_id": "m2_dup",
                "published_at_utc": pd.Timestamp("2025-02-10T10:00:00Z"),
                "source": "tg_matriks",
                "macro_scope": "TR_MACRO",
                "title": "Ocak enflasyonu aciklandi",
                "body": "TUIK ocak verisini yayimladi.",
            },
            {
                "news_id": "m3_after_26h",
                "published_at_utc": pd.Timestamp("2025-02-11T10:00:00Z"),
                "source": "tg_bloomberg",
                "macro_scope": "TR_MACRO",
                "title": "Enflasyon verisi",
                "body": "TUIK ocak enflasyonu aciklandi.",
            },
        ]
    )
    embeddings_map = {
        "m1": base,
        "m2_dup": dup_2h,
        "m3_after_26h": same_26h,
    }

    result = mod.deduplicate_macro_global(
        macro_df,
        embeddings_map,
        window_hours=24,
        threshold=0.85,
    )

    assert list(result["news_id"]) == ["m1", "m3_after_26h"]


def test_run_split_and_dedup_end_to_end():
    mod = _get_dedup_module()
    cfg = DedupConfig()

    base = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    dup_vec = _unit_vec_with_cosine(base, 0.96)
    other_vec = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    news_df = pd.DataFrame(
        [
            {
                "news_id": "n_tg",
                "published_at_utc": pd.Timestamp("2025-02-10T10:10:00Z"),
                "source": "tg_bloomberg",
                "language": "tr",
                "title": "THYAO sozlesme",
                "body": "Ilk haber",
                "scope": "TICKER",
                "tickers": ["THYAO"],
                "disclosureClass": "OTHER",
            },
            {
                "news_id": "n_kap",
                "published_at_utc": pd.Timestamp("2025-02-10T10:11:00Z"),
                "source": "kap",
                "language": "tr",
                "title": "THYAO KAP Resmi",
                "body": "Resmi aciklama",
                "scope": "TICKER",
                "tickers": ["THYAO"],
                "disclosureClass": "YENI_IS",
            },
            {
                "news_id": "n_macro_4",
                "published_at_utc": pd.Timestamp("2025-02-10T10:20:00Z"),
                "source": "tg_matriks",
                "language": "tr",
                "title": "Genel sektor",
                "body": "4 hisse",
                "scope": "TICKER",
                "tickers": ["THYAO", "ASELS", "EREGL", "SISE"],
                "disclosureClass": "OTHER",
            },
        ]
    )

    embeddings_df = pd.DataFrame(
        [
            {
                "news_id": "n_tg",
                "embedding": base.tolist(),
                "zs_fin_pos": np.float32(0.4),
                "zs_fin_neg": np.float32(0.1),
                "zs_fin_diff": np.float32(0.3),
            },
            {
                "news_id": "n_kap",
                "embedding": dup_vec.tolist(),
                "zs_fin_pos": np.float32(0.8),
                "zs_fin_neg": np.float32(0.05),
                "zs_fin_diff": np.float32(0.75),
            },
            {
                "news_id": "n_macro_4",
                "embedding": other_vec.tolist(),
                "zs_fin_pos": np.float32(0.2),
                "zs_fin_neg": np.float32(0.2),
                "zs_fin_diff": np.float32(0.0),
            },
        ]
    )

    events_out, macro_out = mod.run_split_and_dedup(news_df, embeddings_df, cfg)

    assert len(events_out) == 1
    assert events_out.iloc[0]["source"] == "kap"
    assert events_out.iloc[0]["published_at_utc"] == pd.Timestamp("2025-02-10T10:10:00Z")
    assert events_out.iloc[0]["disclosureClass"] == "YENI_IS"
    assert "zs_fin_diff" in events_out.columns

    assert len(macro_out) == 1
    assert macro_out.iloc[0]["news_id"] == "n_macro_4"
    assert macro_out.iloc[0]["macro_scope"] == "TR_MACRO"
    assert "zs_fin_diff" in macro_out.columns
