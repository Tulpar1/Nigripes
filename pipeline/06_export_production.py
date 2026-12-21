"""Phase 2 production exporter: ONNX ensemble bundles, OOF thresholds, BGE-M3 INT8, and golden vectors.

Designed to run in free CPU Colab (~2-3 minutes) using cached Drive embeddings and Qwen-14B scores:
  - overnight_mid: Qwen-14B-enabled (tech_only + full_hybrid) with linear LogisticRegression stacker
  - intraday_mid:  100% local No-LLM (llm_* dropped, train_on_catalysts_only=True) (tech_only + full_hybrid)
"""

from __future__ import annotations

import importlib
import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from pipeline.kap_analyzer import analyze_kap_disclosure, compute_terp
from pipeline.sector_router import load_sector_registry, score_macro_news_for_sectors

if TYPE_CHECKING:
    from pipeline.config_loader import PipelineConfig


def _compute_oof_thresholds(
    tech_oof: pd.DataFrame,
    hybrid_oof: pd.DataFrame,
) -> dict[str, float]:
    """Compute empirical production quantile thresholds from Walk-Forward OOF predictions."""
    tech_p = pd.to_numeric(tech_oof["p_up"], errors="coerce").dropna().to_numpy(dtype=np.float64)
    hyb_p = pd.to_numeric(hybrid_oof["p_up"], errors="coerce").dropna().to_numpy(dtype=np.float64)
    std_col = hybrid_oof["p_up_std"] if "p_up_std" in hybrid_oof.columns else pd.Series(dtype=np.float64)
    hyb_std = pd.to_numeric(std_col, errors="coerce").dropna().to_numpy(dtype=np.float64)

    return {
        "tech_p95": float(np.quantile(tech_p, 0.95)) if len(tech_p) else 1.0,
        "tech_p90": float(np.quantile(tech_p, 0.90)) if len(tech_p) else 1.0,
        "hybrid_p95": float(np.quantile(hyb_p, 0.95)) if len(hyb_p) else 1.0,
        "hybrid_p90": float(np.quantile(hyb_p, 0.90)) if len(hyb_p) else 1.0,
        "hybrid_p05": float(np.quantile(hyb_p, 0.05)) if len(hyb_p) else 0.0,
        "p_up_std_median": float(np.median(hyb_std)) if len(hyb_std) else 1.0,
        "n_tech_oof": float(len(tech_p)),
        "n_hybrid_oof": float(len(hyb_p)),
    }


def _drop_llm_columns(df: pd.DataFrame) -> pd.DataFrame:
    drop_cols = [c for c in df.columns if c.startswith("llm_")]
    return df.drop(columns=drop_cols).copy() if drop_cols else df.copy()


def _sample_golden_rows(
    head_name: str,
    hybrid_oof: pd.DataFrame,
    tech_oof: pd.DataFrame,
    max_rows: int = 25,
) -> list[dict[str, Any]]:
    if len(hybrid_oof) == 0:
        return []
    merged = hybrid_oof.merge(
        tech_oof[["fold_id", "row_idx", "p_up"]].rename(columns={"p_up": "tech_p_up"}),
        on=["fold_id", "row_idx"],
        how="left",
    )
    tail = merged.tail(max_rows).reset_index(drop=True)
    rows: list[dict[str, Any]] = []
    for r in tail.itertuples(index=False):
        rows.append(
            {
                "head": head_name,
                "fold_id": int(getattr(r, "fold_id", 0)),
                "row_idx": int(getattr(r, "row_idx", 0)),
                "ticker": str(getattr(r, "ticker", "")),
                "entry_ts": str(getattr(r, "entry_ts", "")),
                "p_down": float(getattr(r, "p_down", 0.0)),
                "p_neutral": float(getattr(r, "p_neutral", 0.0)),
                "p_up": float(getattr(r, "p_up", 0.0)),
                "tech_p_up": float(getattr(r, "tech_p_up", 0.0)) if pd.notna(getattr(r, "tech_p_up", np.nan)) else 0.0,
                "p_up_std": float(getattr(r, "p_up_std", 0.0)) if hasattr(r, "p_up_std") else 0.0,
                "kap_signal_score": float(getattr(r, "kap_signal_score", 0.0)) if hasattr(r, "kap_signal_score") else 0.0,
                "kap_bedelli_pct": float(getattr(r, "kap_bedelli_pct", 0.0)) if hasattr(r, "kap_bedelli_pct") else 0.0,
            }
        )
    return rows


def build_kaplan_oof_signals_df(
    head_name: str,
    hybrid_oof: pd.DataFrame,
    tech_oof: pd.DataFrame,
    min_warmup_rows: int = 20,
    tz_name: str = "Europe/Istanbul",
) -> pd.DataFrame:
    """Build strictly causal Walk-Forward OOF Playbook signals matching C# PlaybookEvaluator.cs.

    Uses shifted expanding quantiles over prior OOF rows (zero look-ahead) so Kaplan backtests
    can replay historical news signals without peeking into future threshold distributions.
    """
    cols = [
        "ticker",
        "entry_ts_utc",
        "entry_ts_ist",
        "channel",
        "head",
        "fold_id",
        "playbook_code",
        "playbook_name",
        "reason",
        "p_up",
        "tech_p_up",
        "p_down",
        "p_neutral",
        "p_up_std",
        "kap_signal_score",
        "kap_bedelli_pct",
        "bench_ret_1d",
        "bench_ret_1h",
        "news_bar_ret",
        "ret_5d",
        "disclosure_class",
        "y_true",
    ]
    if len(hybrid_oof) == 0:
        return pd.DataFrame(columns=cols)

    channel = "intraday" if "intraday" in head_name.lower() else "overnight"
    tech_sub = (
        tech_oof[["fold_id", "row_idx", "p_up"]].rename(columns={"p_up": "tech_p_up"})
        if len(tech_oof) > 0
        else pd.DataFrame(columns=["fold_id", "row_idx", "tech_p_up"])
    )
    merged = hybrid_oof.merge(tech_sub, on=["fold_id", "row_idx"], how="left")
    merged["entry_ts"] = pd.to_datetime(merged["entry_ts"], utc=True, errors="coerce")
    merged = merged.dropna(subset=["entry_ts"]).sort_values("entry_ts", kind="mergesort").reset_index(drop=True)

    hyb_s = pd.to_numeric(merged["p_up"], errors="coerce")
    tech_s = pd.to_numeric(merged["tech_p_up"], errors="coerce")

    # Strictly causal expanding quantiles (shifted by 1 so row i never sees row i or future rows)
    q_hyb_p05 = hyb_s.expanding(min_periods=min_warmup_rows).quantile(0.05).shift(1)
    q_hyb_p90 = hyb_s.expanding(min_periods=min_warmup_rows).quantile(0.90).shift(1)
    q_hyb_p95 = hyb_s.expanding(min_periods=min_warmup_rows).quantile(0.95).shift(1)
    q_tech_p90 = tech_s.expanding(min_periods=min_warmup_rows).quantile(0.90).shift(1)
    q_tech_p95 = tech_s.expanding(min_periods=min_warmup_rows).quantile(0.95).shift(1)

    code_names = {
        1: "OvernightSniperSc5",
        2: "IntradayShadowSc4",
        3: "Neutral",
        4: "IntradayFastExitVeto",
        5: "HardVeto",
    }

    records: list[dict[str, Any]] = []
    ist_series = merged["entry_ts"].dt.tz_convert(tz_name)

    for i, r in enumerate(merged.itertuples(index=False)):
        h_up = float(getattr(r, "p_up", 0.0))
        t_up = float(getattr(r, "tech_p_up", np.nan)) if pd.notna(getattr(r, "tech_p_up", np.nan)) else np.nan
        h_dn = float(getattr(r, "p_down", 0.0))
        h_neu = float(getattr(r, "p_neutral", 0.0))
        h_std = float(getattr(r, "p_up_std", 0.0)) if hasattr(r, "p_up_std") else 0.0
        kap_score = float(getattr(r, "kap_signal_score", 0.0)) if hasattr(r, "kap_signal_score") else 0.0
        kap_bedelli = float(getattr(r, "kap_bedelli_pct", 0.0)) if hasattr(r, "kap_bedelli_pct") else 0.0
        b1d = float(getattr(r, "bench_ret_1d", 0.0)) if hasattr(r, "bench_ret_1d") else 0.0
        b1h = float(getattr(r, "bench_ret_1h", 0.0)) if hasattr(r, "bench_ret_1h") else 0.0
        nbar = float(getattr(r, "news_bar_ret", 0.0)) if (hasattr(r, "news_bar_ret") and pd.notna(getattr(r, "news_bar_ret"))) else 0.0
        r5d = float(getattr(r, "ret_5d", 0.0)) if (hasattr(r, "ret_5d") and pd.notna(getattr(r, "ret_5d"))) else 0.0

        p05 = float(q_hyb_p05.iat[i]) if pd.notna(q_hyb_p05.iat[i]) else np.nan
        hp90 = float(q_hyb_p90.iat[i]) if pd.notna(q_hyb_p90.iat[i]) else np.nan
        hp95 = float(q_hyb_p95.iat[i]) if pd.notna(q_hyb_p95.iat[i]) else np.nan
        tp90 = float(q_tech_p90.iat[i]) if pd.notna(q_tech_p90.iat[i]) else np.nan
        tp95 = float(q_tech_p95.iat[i]) if pd.notna(q_tech_p95.iat[i]) else np.nan

        kap_bearish = (kap_score <= -0.8) or (kap_bedelli > 0.0)
        model_bottom5 = (not np.isnan(p05)) and (h_up <= p05)
        green_xu100 = (b1d >= 0.0) and (b1h >= 0.0)

        if kap_bearish or model_bottom5:
            code = 4 if channel == "intraday" else 5
            if kap_bedelli > 0.0:
                reason = f"HARD_VETO(Bedelli={kap_bedelli:.2%})"
            elif kap_score <= -0.8:
                reason = f"HARD_VETO(KAP_Neg={kap_score:.2f})"
            else:
                reason = f"HARD_VETO(Bottom5%_pUp={h_up:.3f}<={p05:.3f})"
        elif (
            channel == "overnight"
            and (not np.isnan(t_up))
            and (not np.isnan(tp95))
            and (not np.isnan(hp95))
            and (t_up >= tp95)
            and (h_up >= hp95)
            and green_xu100
        ):
            code = 1
            reason = f"SC5_DUAL_TOP5(tech={t_up:.3f},hyb={h_up:.3f})"
        elif (
            channel == "intraday"
            and (not np.isnan(t_up))
            and (not np.isnan(tp90))
            and (not np.isnan(hp90))
            and (t_up >= tp90)
            and (h_up >= hp90)
            and green_xu100
            and (nbar > 0.0)
            and (r5d < 0.08)
        ):
            code = 2
            reason = f"SC4_INTRA_SHADOW(tech={t_up:.3f},hyb={h_up:.3f})"
        else:
            code = 3
            reason = "NEUTRAL"

        records.append(
            {
                "ticker": str(getattr(r, "ticker", "")),
                "entry_ts_utc": merged["entry_ts"].iat[i].strftime("%Y-%m-%dT%H:%M:%SZ"),
                "entry_ts_ist": ist_series.iat[i].strftime("%Y-%m-%d %H:%M:%S"),
                "channel": channel,
                "head": head_name,
                "fold_id": int(getattr(r, "fold_id", 0)),
                "playbook_code": code,
                "playbook_name": code_names[code],
                "reason": reason,
                "p_up": round(h_up, 6),
                "tech_p_up": round(t_up, 6) if not np.isnan(t_up) else np.nan,
                "p_down": round(h_dn, 6),
                "p_neutral": round(h_neu, 6),
                "p_up_std": round(h_std, 6),
                "kap_signal_score": round(kap_score, 4),
                "kap_bedelli_pct": round(kap_bedelli, 4),
                "bench_ret_1d": round(b1d, 6),
                "bench_ret_1h": round(b1h, 6),
                "news_bar_ret": round(nbar, 6),
                "ret_5d": round(r5d, 6),
                "disclosure_class": str(getattr(r, "disclosureClass", "UNKNOWN")),
                "y_true": int(getattr(r, "y_true", 0)),
            }
        )

    return pd.DataFrame(records, columns=cols)


def export_production_artifacts(
    overnight_labeled: pd.DataFrame,
    intraday_labeled: pd.DataFrame,
    cfg: PipelineConfig,
    output_dir: str | Path,
    pos_proto_vec: list[float] | np.ndarray | None = None,
    neg_proto_vec: list[float] | np.ndarray | None = None,
    export_onnx: bool = True,
) -> dict[str, Any]:
    """Train & export production ONNX bundles, empirical thresholds, and golden parity vectors."""
    m04 = importlib.import_module("pipeline.04_train_wf")

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Force linear LogisticRegression text stacker for exact pure-math C# parity (no PyTorch MLP dep)
    base_train_cfg = cfg.training.model_copy(update={"use_neural_text_stacker": False})

    specs = [
        (
            "overnight_mid",
            overnight_labeled,
            "y_mid",
            "label_end_ts_mid",
            base_train_cfg.model_copy(update={"train_on_catalysts_only": False}),
            True,  # keeps Qwen-14B llm_* features (Night API)
        ),
        (
            "intraday_mid",
            _drop_llm_columns(intraday_labeled),
            "y_mid",
            "label_end_ts_mid",
            base_train_cfg.model_copy(update={"train_on_catalysts_only": True}),
            False,  # 100% local No-LLM mode
        ),
    ]

    all_thresholds: dict[str, dict[str, float]] = {}
    golden_rows: list[dict[str, Any]] = []
    kaplan_signal_frames: list[pd.DataFrame] = []
    manifest: dict[str, Any] = {
        "embed_model": cfg.nlp.embed_model,
        "heads": {},
    }

    for head_name, head_df, target_col, label_end_col, t_cfg, uses_night_llm in specs:
        if len(head_df) == 0:
            print(f"[export] Skipping {head_name}: empty dataframe")
            continue

        print(f"\n[export] Training production bundle [{head_name}] (uses_night_llm={uses_night_llm}, rows={len(head_df):,})...")
        wf = m04.train_ablation_suite(
            df=head_df,
            target_col=target_col,
            label_end_col=label_end_col,
            cfg=t_cfg,
            variants=("tech_only", "full_hybrid"),
        )

        th = _compute_oof_thresholds(wf["tech_only"].oof_df, wf["full_hybrid"].oof_df)
        all_thresholds[head_name] = th
        print(
            f"[export] [{head_name}] Thresholds: tech_p95={th['tech_p95']:.4f}, "
            f"hybrid_p95={th['hybrid_p95']:.4f}, hybrid_p05={th['hybrid_p05']:.4f}"
        )

        head_dir = out_root / head_name
        exported_head: dict[str, Any] = {"uses_night_llm": uses_night_llm, "thresholds": th, "variants": {}}
        for variant in ("tech_only", "full_hybrid"):
            var_bundle = wf[variant].final_bundle
            if not var_bundle:
                continue
            v_dir = head_dir / variant
            v_files = m04.export_csharp_bundle(
                bundle=var_bundle,
                output_dir=v_dir,
                pos_proto_vec=pos_proto_vec if variant == "full_hybrid" else None,
                neg_proto_vec=neg_proto_vec if variant == "full_hybrid" else None,
                embed_model=cfg.nlp.embed_model,
                export_onnx=export_onnx,
                thresholds=th,
            )
            exported_head["variants"][variant] = {k: str(v) for k, v in v_files.items()}
            print(f"[export] [{head_name}/{variant}] Exported -> {list(v_files.keys())}")

        manifest["heads"][head_name] = exported_head
        golden_rows.extend(
            _sample_golden_rows(head_name, wf["full_hybrid"].oof_df, wf["tech_only"].oof_df, max_rows=25)
        )
        kaplan_signal_frames.append(
            build_kaplan_oof_signals_df(
                head_name=head_name,
                hybrid_oof=wf["full_hybrid"].oof_df,
                tech_oof=wf["tech_only"].oof_df,
                tz_name=cfg.data.timezone_default,
            )
        )

    th_path = out_root / "thresholds.json"
    th_path.write_text(json.dumps(all_thresholds, indent=2), encoding="utf-8")

    gv_path = out_root / "golden_vectors.json"
    gv_path.write_text(json.dumps({"rows": golden_rows}, indent=2), encoding="utf-8")

    signals_csv_path = out_root / "kaplan_news_signals.csv"
    if kaplan_signal_frames:
        all_signals_df = pd.concat(kaplan_signal_frames, ignore_index=True)
        all_signals_df = all_signals_df.sort_values(["entry_ts_utc", "ticker", "head"], kind="mergesort")
    else:
        all_signals_df = build_kaplan_oof_signals_df("overnight_mid", pd.DataFrame(), pd.DataFrame())
    all_signals_df.to_csv(signals_csv_path, index=False, encoding="utf-8")
    manifest["kaplan_news_signals_csv"] = str(signals_csv_path)
    manifest["kaplan_news_signals_rows"] = int(len(all_signals_df))

    mf_path = out_root / "export_manifest.json"
    mf_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"\n[export] Done! thresholds={th_path}, golden={gv_path}, "
        f"kaplan_signals={signals_csv_path} ({len(all_signals_df):,} rows), manifest={mf_path}"
    )
    return manifest


def export_bge_m3_int8_onnx(
    output_dir: str | Path,
    model_name: str = "BAAI/bge-m3",
) -> dict[str, Path]:
    """Export BAAI/bge-m3 to dynamic INT8 ONNX + copy sentencepiece.bpe.model for .NET 10 serving.

    Requires: pip install -q "optimum[onnxruntime]" onnxruntime transformers huggingface_hub
    """
    from huggingface_hub import hf_hub_download
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from optimum.onnxruntime import ORTModelForFeatureExtraction

    out_dir = Path(output_dir)
    fp32_dir = out_dir / "_fp32_tmp"
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_dir.mkdir(parents=True, exist_ok=True)

    print(f"[bge-m3] Exporting FP32 ONNX for {model_name}...")
    ort_model = ORTModelForFeatureExtraction.from_pretrained(model_name, export=True)
    ort_model.save_pretrained(str(fp32_dir))

    src_onnx = fp32_dir / "model.onnx"
    dst_int8 = out_dir / "bge_m3_int8.onnx"
    print(f"[bge-m3] Quantizing dynamically to INT8 -> {dst_int8} ...")
    quantize_dynamic(
        model_input=str(src_onnx),
        model_output=str(dst_int8),
        weight_type=QuantType.QInt8,
        per_channel=True,
    )

    sp_local = Path(hf_hub_download(repo_id=model_name, filename="sentencepiece.bpe.model"))
    dst_sp = out_dir / "sentencepiece.bpe.model"
    shutil.copy2(sp_local, dst_sp)

    # Clean up temporary FP32 export to save Drive/disk space
    shutil.rmtree(fp32_dir, ignore_errors=True)

    print(f"[bge-m3] Ready: {dst_int8} ({dst_int8.stat().st_size / 1e6:.1f} MB) + {dst_sp}")
    return {"onnx_int8": dst_int8, "sentencepiece": dst_sp}


def build_deterministic_golden_fixture(output_path: str | Path) -> Path:
    """Generate deterministic Python parity fixture for KapAnalyzer, TERP, and SectorRouter."""
    m00 = importlib.import_module("pipeline.00_normalize")
    derive_kap_disclosure_class = m00.derive_kap_disclosure_class

    kap_cases = [
        {"name": "bedelsiz_spk_approved", "source": "kap", "disclosure_class": "SERMAYE",
         "title": "Bedelsiz Sermaye Artırımı Hakkında SPK Onayı",
         "body": "Şirketimizin %300 oranında iç kaynaklardan bedelsiz sermaye artırımı başvurusu SPK tarafından onaylanmıştır."},
        {"name": "bedelli_board", "source": "kap", "disclosure_class": "SERMAYE",
         "title": "Bedelli Sermaye Artırımı Kararı",
         "body": "Yönetim kurulu kararı ile %100 oranında bedelli sermaye artırımı yapılmasına karar verilmiştir."},
        {"name": "karma_sermaye", "source": "kap", "disclosure_class": "SERMAYE",
         "title": "Sermaye Artırımı Hakkında",
         "body": "Şirketimizin %200 bedelsiz ve %50 bedelli sermaye artırımı için SPK'ya başvuru yapılmıştır."},
        {"name": "tahsisli", "source": "kap", "disclosure_class": "SERMAYE",
         "title": "Tahsisli Sermaye Artırımı",
         "body": "Nitelikli yatırımcılara tahsisli sermaye artırımı için yönetim kurulu kararı alınmıştır."},
        {"name": "yeni_is_rev_pct", "source": "kap", "disclosure_class": "YENI_IS",
         "title": "Yeni İş İlişkisi",
         "body": "Yeni iş ilişkisi kapsamında imzalanan sözleşme kamuya açıklanan son yıllık hasılata oranı %18,5'tir. Tutar 120 milyon USD'dir."},
        {"name": "yeni_is_fx_only", "source": "kap", "disclosure_class": "YENI_IS",
         "title": "İhale Sözleşmesi",
         "body": "Şirketimiz 5 milyon EUR tutarında sözleşme imzalanmıştır."},
        {"name": "is_iptal", "source": "kap", "disclosure_class": "YENI_IS",
         "title": "İhale İptali",
         "body": "Daha önce açıklanan ihale iptal edilmiş ve sözleşmenin feshi gerçekleştirilmiştir."},
        {"name": "temettu_pozitif", "source": "kap", "disclosure_class": "TEMETTU",
         "title": "Kar Payı Dağıtım Teklifi",
         "body": "Hisse başına brüt 4,50 TL nakit temettü dağıtılmasına karar verilmiştir."},
        {"name": "temettu_yok", "source": "kap", "disclosure_class": "TEMETTU",
         "title": "Kar Payı Dağıtım İşlemlerine İlişkin Bildirim",
         "body": "2025 yılı karının dağıtılmamasına karar verilmiştir."},
        {"name": "geri_alim_program", "source": "kap", "disclosure_class": "ODA_GENEL",
         "title": "Pay Geri Alım Programı",
         "body": "Yönetim kurulu tarafından 500 milyon TL tutarında yeni bir pay geri alım programının başlatılmasına karar verilmiştir."},
        {"name": "negatif_sok_ceza", "source": "kap", "disclosure_class": "ODA_GENEL",
         "title": "İdari Para Cezası Bildirimi",
         "body": "Rekabet Kurumu soruşturması sonucunda şirketimize idari para cezası verilmiştir."},
        {"name": "non_kap", "source": "bloomberght", "disclosure_class": "NON_KAP",
         "title": "Bedelsiz sermaye artırımı beklentisi",
         "body": "Piyasada %500 bedelsiz beklentisi konuşuluyor."},
    ]

    terp_cases = [
        {"cum_price": 100.0, "bedelli_ratio": 1.0, "bedelsiz_ratio": 0.0, "rights_price": 1.0, "cash_dividend": 0.0},
        {"cum_price": 120.0, "bedelli_ratio": 0.0, "bedelsiz_ratio": 2.0, "rights_price": 1.0, "cash_dividend": 0.0},
        {"cum_price": 50.0, "bedelli_ratio": 0.5, "bedelsiz_ratio": 1.0, "rights_price": 2.0, "cash_dividend": 5.0},
    ]

    sector_cases = [
        {"name": "banvit_china", "title": "China lifts ban on Turkish poultry exports",
         "body": "Beijing officially reopened market access for Turkish chicken producers.", "zs_fin_diff": 0.4},
        {"name": "brent_spike", "title": "Brent petrol fiyatı sert yükseldi",
         "body": "Brent oil surged 6% amid Middle East supply disruption.", "zs_fin_diff": -0.2},
        {"name": "tcmb_rate_cut", "title": "TCMB sürpriz faiz indirimi yaptı",
         "body": "Merkez Bankası politika faizini 250 baz puan indirdi.", "zs_fin_diff": 0.5},
    ]

    reg = load_sector_registry()
    payload = {
        "kap_cases": [
            {
                **c,
                "expected_disclosure_class": derive_kap_disclosure_class(c["title"], c["source"]),
                "expected": analyze_kap_disclosure(c["title"], c["body"], c["source"], c["disclosure_class"]).to_feature_dict()
                | {"event_type": analyze_kap_disclosure(c["title"], c["body"], c["source"], c["disclosure_class"]).event_type},
            }
            for c in kap_cases
        ],
        "terp_cases": [
            {**t, "expected": float(compute_terp(**t))} for t in terp_cases
        ],
        "sector_cases": [
            {
                **s,
                "expected_hits": score_macro_news_for_sectors(s["title"], s["body"], s["zs_fin_diff"], registry=reg),
            }
            for s in sector_cases
        ],
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
