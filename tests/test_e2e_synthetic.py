"""End-to-end synthetic pipeline test (00 -> 05) plus Colab notebook validation."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.config_loader import (
    BacktestConfig,
    DataConfig,
    DedupConfig,
    LabelingConfig,
    NlpConfig,
    PipelineConfig,
    RoutingConfig,
    TrainingConfig,
)


class _DeterministicMockBackend:
    """Fast deterministic embedding backend for E2E synthetic testing."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            low = text.lower()
            seed = sum(ord(ch) for ch in text[:40]) + i
            rng = np.random.default_rng(seed)
            vec = rng.normal(0.0, 0.2, size=self.dim).astype(np.float32)
            if "rekor" in low or "kar" in low or "ihale" in low:
                vec[0] += 3.0
                vec[1] += 1.5
            elif "zarar" in low or "ceza" in low or "fesih" in low:
                vec[0] -= 3.0
                vec[1] -= 1.5
            norm = float(np.linalg.norm(vec))
            out[i] = vec / max(norm, 1e-6)
        return out


def _build_synthetic_ohlcv(trading_dates: pd.DatetimeIndex, seed: int = 123) -> pd.DataFrame:
    """Build compact multi-month 5m OHLCV for THYAO, ASELS, XU100 with realistic intraday drift."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    # 12 bars per day (10:00..10:55 + 11:00..11:55 -> 24 bars from 10:00 to 11:55) keeps E2E fast
    bar_offsets = pd.timedelta_range("10:00:00", "11:55:00", freq="5min")
    base_prices = {"THYAO": 100.0, "ASELS": 50.0, "XU100": 10000.0}

    for d in trading_dates:
        day_str = d.strftime("%Y-%m-%d")
        day_start_local = pd.Timestamp(f"{day_str} 00:00:00", tz="Europe/Istanbul")
        for ticker in ("THYAO", "ASELS", "XU100"):
            price = base_prices[ticker]
            for offset in bar_offsets:
                ts_utc = (day_start_local + offset).tz_convert("UTC")
                ret = float(rng.normal(0.0005, 0.004))
                new_close = max(price * (1.0 + ret), 1.0)
                high = max(price, new_close) * (1.0 + abs(float(rng.normal(0.002, 0.002))))
                low = min(price, new_close) * (1.0 - abs(float(rng.normal(0.002, 0.002))))
                rows.append(
                    {
                        "timestamp": ts_utc,
                        "ticker": ticker,
                        "open": np.float32(price),
                        "high": np.float32(high),
                        "low": np.float32(low),
                        "close": np.float32(new_close),
                        "volume": np.float32(rng.uniform(500.0, 2000.0)),
                        "interval": "5m",
                    }
                )
                price = new_close
            base_prices[ticker] = price
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.as_unit("ns")
    return df


def _build_synthetic_news(trading_dates: pd.DatetimeIndex, seed: int = 456) -> pd.DataFrame:
    """Build synthetic master_news with both TICKER events and TR_MACRO items across all dates."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    pos_titles = [
        "Şirket rekor kar ve yeni ihale sözleşmesi açıkladı",
        "Şirket güçlü kar büyümesi bildirdi",
    ]
    neg_titles = [
        "Şirket zarar açıkladı ve idari para cezası aldı",
        "Şirket sözleşme feshi ve zarar duyurdu",
    ]
    neutral_titles = [
        "Yönetim kurulu olağan toplantı gündemini paylaştı",
        "Genel kurul tarih değişikliği duyurusu yapıldı",
    ]

    news_id = 0
    for idx, d in enumerate(trading_dates):
        day_str = d.strftime("%Y-%m-%d")
        # 1 ticker event every day at 10:15 Istanbul
        ticker = "THYAO" if idx % 2 == 0 else "ASELS"
        choice = idx % 3
        if choice == 0:
            title = pos_titles[idx % len(pos_titles)] + f" #{idx}"
            source, disc = "kap", "ODA"
        elif choice == 1:
            title = neg_titles[idx % len(neg_titles)] + f" #{idx}"
            source, disc = "reuters", None
        else:
            title = neutral_titles[idx % len(neutral_titles)] + f" #{idx}"
            source, disc = "kap", "FR"

        ts_event = pd.Timestamp(f"{day_str} 10:15:00", tz="Europe/Istanbul").tz_convert("UTC")
        rows.append(
            {
                "news_id": f"n_{news_id}",
                "published_at_utc": ts_event,
                "has_exact_time": True,
                "language": "tr",
                "source": source,
                "title": title,
                "body": f"Detaylı açıklama metni {title} ve finansal sonuçlar.",
                "scope": "TICKER",
                "tickers": [ticker],
                "disclosureClass": disc,
            }
        )
        news_id += 1

        # 1 TR_MACRO item every 2 days at 10:05 Istanbul
        if idx % 2 == 0:
            ts_macro = pd.Timestamp(f"{day_str} 10:05:00", tz="Europe/Istanbul").tz_convert("UTC")
            m_title = (
                f"TCMB enflasyon ve büyüme raporu rekor kar beklentisi #{idx}"
                if rng.random() > 0.5
                else f"Piyasada zarar ve daralma endişesi #{idx}"
            )
            rows.append(
                {
                    "news_id": f"n_{news_id}",
                    "published_at_utc": ts_macro,
                    "has_exact_time": True,
                    "language": "tr",
                    "source": "aa",
                    "title": m_title,
                    "body": f"Makroekonomik değerlendirme {m_title}",
                    "scope": "TR_MACRO",
                    "tickers": [],
                    "disclosureClass": None,
                }
            )
            news_id += 1

    return pd.DataFrame(rows)


def test_e2e_synthetic_pipeline_runs_and_emits_ablation_report(tmp_path: Path):
    """Run full 00 -> 05 pipeline on synthetic multi-month data and validate Colab notebook JSON."""
    m00 = importlib.import_module("pipeline.00_normalize")
    m01_emb = importlib.import_module("pipeline.01_embed")
    m01_dedup = importlib.import_module("pipeline.01_dedup_link")
    m02 = importlib.import_module("pipeline.02_align_split")
    m03 = importlib.import_module("pipeline.03_labeling")
    m04 = importlib.import_module("pipeline.04_train_wf")
    m05 = importlib.import_module("pipeline.05_backtest")

    cfg = PipelineConfig(
        data=DataConfig(
            include_global_macro=False,
            ohlcv_interval="5m",
            benchmark_ticker="XU100",
            timezone_default="Europe/Istanbul",
        ),
        nlp=NlpConfig(
            batch_size=32,
            checkpoint_every_rows=100,
            pos_prototypes=["Şirket rekor kar ve ihale açıkladı."],
            neg_prototypes=["Şirket zarar ve idari para cezası açıkladı."],
        ),
        dedup=DedupConfig(
            dedup_window_hours=24,
            dedup_cosine_threshold=0.95,
            max_tickers_per_event=3,
            preserve_kap_source=True,
        ),
        routing=RoutingConfig(
            overnight_regime="post_open_1005",
            intraday_start="10:05",
            intraday_end="17:30",
            eod_cap_time="17:55",
            zscore_window_days=10,
            zscore_min_periods_days=3,
            warmup_days=5,
            macro_windows_minutes=[60, 240],
            atr_period=5,
            vol_anomaly_window=5,
        ),
        labeling=LabelingConfig(
            short_horizon_bars=3,
            mid_horizon_bars=8,
            tp_atr_mult=1.0,
            sl_atr_mult=1.0,
            min_barrier_pct=0.003,
            eod_cap_time="17:55",
        ),
        training=TrainingConfig(
            train_months=3,
            calib_months=1,
            test_months=1,
            step_months=1,
            embargo_hours=24,
            inner_cv_splits=3,
            logreg_c=0.5,
            pca_components=4,
            calibration_method="sigmoid",
            class_weight=None,
            random_state=42,
        ),
        backtest=BacktestConfig(
            one_way_cost_bps=25,
            min_confidence_tau=0.35,
            limit_lock_pct=0.095,
            allow_short=False,
            max_concurrent_positions=5,
            pessimistic_same_bar_sl=True,
            min_profit_factor_gate=1.25,
        ),
    )

    # ~7 months of business days (~150 trading days) -> enough for warmup + 2 walk-forward folds
    trading_dates = pd.bdate_range("2023-01-02", "2023-07-31")
    raw_ohlcv = _build_synthetic_ohlcv(trading_dates)
    raw_news = _build_synthetic_news(trading_dates)

    # 00_normalize
    norm_news = m00.validate_news_contract(raw_news, include_global_macro=cfg.data.include_global_macro)
    norm_ohlcv = m00.normalize_ohlcv(raw_ohlcv, interval=cfg.data.ohlcv_interval, tz_source=cfg.data.timezone_default)
    assert len(norm_news) > 0 and len(norm_ohlcv) > 0

    # 01_embed (mock backend)
    emb_path = m01_emb.extract_embeddings_chunked(
        news_df=norm_news,
        cfg=cfg.nlp,
        output_dir=tmp_path / "embeddings",
        encoder=_DeterministicMockBackend(dim=16),
    )
    emb_df = pd.read_parquet(emb_path)
    assert len(emb_df) == len(norm_news)

    # 01_dedup_link
    events_df, macro_df = m01_dedup.run_split_and_dedup(norm_news, emb_df, cfg.dedup)
    assert len(events_df) > 0 and len(macro_df) > 0

    # 02_align_split
    macro_grid = m02.build_macro_context_grid(macro_df, cfg.routing, tz_name=cfg.data.timezone_default)
    tech_df = m02.compute_technical_context(norm_ohlcv, cfg.data.benchmark_ticker, cfg.routing, tz_name=cfg.data.timezone_default)
    intraday_df, _overnight_df = m02.route_and_align(
        events_df, macro_grid, tech_df, norm_ohlcv, cfg.routing, tz_name=cfg.data.timezone_default
    )
    assert len(intraday_df) > 0

    # 03_labeling
    intraday_labeled = m03.label_multi_horizon(
        intraday_df,
        norm_ohlcv,
        channel="intraday",
        cfg=cfg.labeling,
        benchmark_ticker=cfg.data.benchmark_ticker,
        tz_name=cfg.data.timezone_default,
    )
    assert len(intraday_labeled) > 0

    # 04_train_wf
    ablation_wf = m04.train_ablation_suite(
        df=intraday_labeled,
        target_col="y_short",
        label_end_col="label_end_ts_short",
        cfg=cfg.training,
    )
    assert set(ablation_wf.keys()) == {"tech_only", "nlp_macro_only", "full_hybrid"}
    for res in ablation_wf.values():
        assert len(res.oof_df) > 0

    # 05_backtest
    report = m05.run_ablation_backtest(
        ablation_results=ablation_wf,
        ohlcv_df=norm_ohlcv,
        horizon_bars=cfg.labeling.short_horizon_bars,
        cfg=cfg.backtest,
        eod_cap_time=cfg.labeling.eod_cap_time,
    )
    json_path, md_path = m05.save_ablation_report(report, tmp_path / "reports")
    assert json_path.exists()
    assert md_path.exists()

    parsed_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert set(parsed_json["results"].keys()) == {"tech_only", "nlp_macro_only", "full_hybrid"}
    assert "gate_passed" in parsed_json

    # Validate notebooks/colab_runner.ipynb
    nb_path = Path("notebooks/colab_runner.ipynb")
    assert nb_path.exists(), "notebooks/colab_runner.ipynb must exist"
    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb_data["nbformat"] == 4
    assert isinstance(nb_data["cells"], list) and len(nb_data["cells"]) >= 8

    full_source = "\n".join(
        "".join(cell.get("source", [])) for cell in nb_data["cells"]
    )
    for required_token in (
        "drive.mount",
        "/content/work/data",
        "%load_ext autoreload",
        "%autoreload 2",
        "00_normalize",
        "01_embed",
        "01_dedup_link",
        "02_align_split",
        "03_labeling",
        "04_train_wf",
        "05_backtest",
        "intraday_short",
        "intraday_mid",
        "overnight_short",
        "overnight_mid",
        "ablation_report.md",
    ):
        assert required_token in full_source, f"Missing '{required_token}' in colab_runner.ipynb"
