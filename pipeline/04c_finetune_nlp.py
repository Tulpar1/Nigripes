"""Paradigm #3: Purged & Embargoed Walk-Forward Fine-Tuned Turkish Financial Transformer (BIST-BERT).

Instead of relying only on frozen generic embeddings (bge-m3) or zero-shot LLMs,
fine-tunes a Turkish-native Transformer (dbmdz/bert-base-turkish-cased) strictly on
each chronological Train fold to map:
    [Ticker | Sector | MarketCap | FreeFloat | KAP | 5d_Ret] + Title + Body -> P(mfe_up == 1)

Evaluates 3 clean apples-to-apples OOF lanes on the exact same Test folds:
  1. Standalone Fine-Tuned BIST-BERT (`ft_text_p_up`)
  2. Existing Tabular Champion (`full_hybrid` `p_up`)
  3. Multimodal Late-Fusion Blend (`0.65 * full_hybrid + 0.35 * ft_text_p_up`)

Zero look-ahead bias:
  - Fresh model initialized per fold, trained ONLY on `fold.train_idx`.
  - Early stopping checkpoint selected ONLY on `fold.calib_idx` ROC-AUC.
  - Evaluated strictly out-of-sample on `fold.test_idx`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
import importlib
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pipeline.config_loader import BacktestConfig, TrainingConfig

logger = logging.getLogger(__name__)


@dataclass
class FineTuneReport:
    head_name: str
    model_name: str
    n_oof_events: int
    base_hit_15: float
    base_hit_10: float
    ft_auc: float
    hybrid_auc: float
    blend_auc: float
    rows: list[dict[str, Any]] = field(default_factory=list)


def _build_structured_text(row: Any) -> str:
    """Format compact BIST context prefix + Turkish news title & body for BERT."""
    ticker = str(getattr(row, "ticker", "") or "")
    source = str(getattr(row, "source", "") or "")
    disc = str(getattr(row, "disclosureClass", "") or "")
    log_mc = float(getattr(row, "fund_log_mcap", 10.3) or 10.3)
    mcap_bn = (10.0 ** log_mc) / 1e9 if np.isfinite(log_mc) else 20.0
    ff = float(getattr(row, "fund_free_float_pct", 0.30) or 0.30) * 100.0
    kap_s = float(getattr(row, "kap_signal_score", 0.0) or 0.0)
    ret5 = float(getattr(row, "ret_5d", 0.0) or 0.0) * 100.0
    title = str(getattr(row, "title", "") or "").strip()
    body = str(getattr(row, "body", "") or "").strip()[:450]
    header = (
        f"[HISSE:{ticker} | KAYNAK:{source}/{disc} | PD:{mcap_bn:.1f}Mr | "
        f"FD:%{ff:.0f} | KAP:{kap_s:+.1f} | 5G:{ret5:+.1f}%]"
    )
    return f"{header} {title}. {body}"


def _train_predict_one_fold(
    train_texts: list[str],
    y_train: np.ndarray,
    calib_texts: list[str],
    y_calib: np.ndarray,
    test_texts: list[str],
    model_name: str,
    max_len: int = 192,
    epochs: int = 3,
    batch_size: int = 32,
    lr: float = 2e-5,
    seed: int = 42,
) -> np.ndarray:
    """Fine-tune a fresh Transformer on Train, select best epoch on Calib AUC, predict Test."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def _encode(texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=int(max_len),
            return_tensors="pt",
        )
        return enc["input_ids"], enc["attention_mask"]

    tr_ids, tr_mask = _encode(train_texts)
    cal_ids, cal_mask = _encode(calib_texts)
    te_ids, te_mask = _encode(test_texts)

    tr_y_t = torch.tensor(y_train.astype(np.float32), dtype=torch.float32)
    tr_loader = DataLoader(TensorDataset(tr_ids, tr_mask, tr_y_t), batch_size=int(batch_size), shuffle=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=1,
        ignore_mismatched_sizes=True,
    ).to(device)

    pos_rate = float(np.clip(np.mean(y_train), 0.05, 0.95))
    pos_weight = torch.tensor([(1.0 - pos_rate) / pos_rate], dtype=torch.float32, device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=0.02)
    total_steps = max(1, len(tr_loader) * int(epochs))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

    use_amp = torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    def _predict_probs(ids_t: torch.Tensor, mask_t: torch.Tensor) -> np.ndarray:
        model.eval()
        out_probs: list[np.ndarray] = []
        bs_eval = int(batch_size) * 2
        with torch.no_grad():
            for i in range(0, len(ids_t), bs_eval):
                b_ids = ids_t[i : i + bs_eval].to(device, non_blocking=True)
                b_mask = mask_t[i : i + bs_eval].to(device, non_blocking=True)
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=amp_dtype):
                        logits = model(input_ids=b_ids, attention_mask=b_mask).logits.squeeze(-1)
                else:
                    logits = model(input_ids=b_ids, attention_mask=b_mask).logits.squeeze(-1)
                out_probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        return np.concatenate(out_probs, axis=0) if out_probs else np.zeros(0, dtype=np.float32)

    best_auc = -1.0
    best_test_probs = np.full(len(test_texts), pos_rate, dtype=np.float32)

    for ep in range(int(epochs)):
        model.train()
        for b_ids, b_mask, b_y in tr_loader:
            b_ids = b_ids.to(device, non_blocking=True)
            b_mask = b_mask.to(device, non_blocking=True)
            b_y = b_y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    logits = model(input_ids=b_ids, attention_mask=b_mask).logits.squeeze(-1)
                    loss = loss_fn(logits.float(), b_y)
            else:
                logits = model(input_ids=b_ids, attention_mask=b_mask).logits.squeeze(-1)
                loss = loss_fn(logits.float(), b_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        cal_probs = _predict_probs(cal_ids, cal_mask)
        if len(np.unique(y_calib)) >= 2:
            auc = float(roc_auc_score(y_calib, cal_probs))
        else:
            auc = 0.5
        if auc >= best_auc:
            best_auc = auc
            best_test_probs = _predict_probs(te_ids, te_mask).astype(np.float32)

    del model, optimizer, scheduler, tr_ids, tr_mask, cal_ids, cal_mask, te_ids, te_mask
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_test_probs


def run_finetune_walk_forward(
    df: pd.DataFrame,
    target_col: str,
    label_end_col: str,
    hybrid_oof_df: pd.DataFrame,
    ohlcv_df: pd.DataFrame,
    horizon_bars: int,
    train_cfg: TrainingConfig,
    bt_cfg: BacktestConfig,
    head_name: str,
    model_name: str = "dbmdz/bert-base-turkish-cased",
    cache_dir: Path | None = None,
    eod_cap_time: str = "17:55",
    tz_name: str = "Europe/Istanbul",
    time_col: str = "entry_ts",
    ticker_bars: dict[str, dict[str, Any]] | None = None,
    epochs: int = 3,
    batch_size: int = 32,
) -> FineTuneReport:
    """Run strictly causal Walk-Forward BIST-BERT fine-tuning and blend with full_hybrid."""
    m04 = importlib.import_module("pipeline.04_train_wf")
    m05 = importlib.import_module("pipeline.05_backtest")

    work = df.copy()
    if train_cfg.train_on_catalysts_only:
        cat_mask = np.zeros(len(work), dtype=bool)
        if "llm_is_catalyst" in work.columns:
            cat_mask |= pd.to_numeric(work["llm_is_catalyst"], errors="coerce").fillna(0.0).to_numpy() >= 0.5
        if "llm_materiality" in work.columns:
            cat_mask |= pd.to_numeric(work["llm_materiality"], errors="coerce").fillna(0.0).to_numpy() >= 2.0
        if "kap_signal_score" in work.columns:
            cat_mask |= np.abs(pd.to_numeric(work["kap_signal_score"], errors="coerce").fillna(0.0).to_numpy()) >= 0.8
        if "sector_macro_shock_240m" in work.columns:
            cat_mask |= np.abs(pd.to_numeric(work["sector_macro_shock_240m"], errors="coerce").fillna(0.0).to_numpy()) >= 0.6
        if int(cat_mask.sum()) >= 200:
            work = work.loc[cat_mask].copy()
    elif train_cfg.exclude_routine_kap and "disclosureClass" in work.columns:
        is_routine = work["disclosureClass"].astype(str).isin({"ODA_GENEL", "DIGER_KAP"})
        if "llm_is_catalyst" in work.columns and "llm_materiality" in work.columns:
            is_llm_cat = pd.to_numeric(work["llm_is_catalyst"], errors="coerce").fillna(0.0) >= 0.5
            is_llm_mat = pd.to_numeric(work["llm_materiality"], errors="coerce").fillna(0.0) >= 1.0
            work = work.loc[is_llm_cat | is_llm_mat].copy()
        else:
            work = work.loc[~is_routine].copy()

    work[time_col] = pd.to_datetime(work[time_col], utc=True).dt.as_unit("ns")
    work[label_end_col] = pd.to_datetime(work[label_end_col], utc=True).dt.as_unit("ns")
    work = work.sort_values(time_col, ascending=True, kind="mergesort").reset_index(drop=True)

    folds = m04.generate_walk_forward_splits(work[time_col], work[label_end_col], train_cfg)
    if not folds or len(hybrid_oof_df) == 0:
        return FineTuneReport(
            head_name=head_name,
            model_name=model_name,
            n_oof_events=0,
            base_hit_15=0.0,
            base_hit_10=0.0,
            ft_auc=0.5,
            hybrid_auc=0.5,
            blend_auc=0.5,
        )

    cache_path = (Path(cache_dir) / f"ft_oof_{head_name}.parquet") if cache_dir else None
    ft_df: pd.DataFrame | None = None
    if cache_path and cache_path.exists():
        cached = pd.read_parquet(cache_path)
        if len(cached) == len(hybrid_oof_df) and "ft_text_p_up" in cached.columns:
            ft_df = cached

    if ft_df is None:
        all_texts = [_build_structured_text(r) for r in work.itertuples(index=False)]
        oof_chunks: list[pd.DataFrame] = []
        for fold in folds:
            tr_idx = fold.train_idx
            cal_idx = fold.calib_idx
            te_idx = fold.test_idx
            if len(tr_idx) < 30 or len(cal_idx) < 10 or len(te_idx) == 0:
                continue
            y_tr = (work.iloc[tr_idx][target_col].to_numpy(dtype=np.int64) == 1).astype(np.int64)
            y_cal = (work.iloc[cal_idx][target_col].to_numpy(dtype=np.int64) == 1).astype(np.int64)
            if len(np.unique(y_tr)) < 2:
                te_probs = np.full(len(te_idx), float(np.mean(y_tr)), dtype=np.float32)
            else:
                te_probs = _train_predict_one_fold(
                    train_texts=[all_texts[i] for i in tr_idx],
                    y_train=y_tr,
                    calib_texts=[all_texts[i] for i in cal_idx],
                    y_calib=y_cal,
                    test_texts=[all_texts[i] for i in te_idx],
                    model_name=model_name,
                    epochs=epochs,
                    batch_size=batch_size,
                    seed=int(train_cfg.random_state) + int(fold.fold_id),
                )
            oof_chunks.append(
                pd.DataFrame(
                    {
                        "row_idx": te_idx.astype(np.int64),
                        "fold_id": np.full(len(te_idx), int(fold.fold_id), dtype=np.int32),
                        "ft_text_p_up": te_probs.astype(np.float32),
                    }
                )
            )
            print(f"[BIST-BERT:{head_name}] Fold {fold.fold_id + 1}/{len(folds)} done (test={len(te_idx)})")

        if not oof_chunks:
            return FineTuneReport(
                head_name=head_name,
                model_name=model_name,
                n_oof_events=0,
                base_hit_15=0.0,
                base_hit_10=0.0,
                ft_auc=0.5,
                hybrid_auc=0.5,
                blend_auc=0.5,
            )
        ft_df = pd.concat(oof_chunks, ignore_index=True)
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            ft_df.to_parquet(cache_path, index=False)

    # Merge strictly on (fold_id, row_idx) with full_hybrid OOF
    merged = hybrid_oof_df.merge(ft_df[["fold_id", "row_idx", "ft_text_p_up"]], on=["fold_id", "row_idx"], how="inner")
    if len(merged) == 0:
        return FineTuneReport(
            head_name=head_name,
            model_name=model_name,
            n_oof_events=0,
            base_hit_15=0.0,
            base_hit_10=0.0,
            ft_auc=0.5,
            hybrid_auc=0.5,
            blend_auc=0.5,
        )

    # Rank-normalize within each fold before blending so scales match cleanly
    ft_rank = np.zeros(len(merged), dtype=np.float32)
    hyb_rank = np.zeros(len(merged), dtype=np.float32)
    for _fid, grp in merged.groupby("fold_id", sort=False):
        idx = grp.index.to_numpy()
        ft_rank[idx] = grp["ft_text_p_up"].rank(pct=True).to_numpy(dtype=np.float32)
        hyb_rank[idx] = grp["p_up"].rank(pct=True).to_numpy(dtype=np.float32)
    merged["blend_score"] = (0.65 * hyb_rank + 0.35 * ft_rank).astype(np.float32)

    shared_bars = ticker_bars if ticker_bars is not None else m05.build_ticker_bars_index(ohlcv_df, tz_name=tz_name)
    merged["_hit_1pct"] = m05._compute_mfe_hit_flags(
        merged,
        ticker_bars=shared_bars,
        horizon_bars=horizon_bars,
        eod_cap_time=eod_cap_time,
        tz_name=tz_name,
        target_pct=0.010,
        max_adverse_pct=0.025,
    )

    y_bin = (merged["y_true"].to_numpy() == 1).astype(np.int64)
    base_15 = float(np.mean(y_bin))
    base_10 = float(np.mean(merged["_hit_1pct"].to_numpy() > 0.5))
    ft_auc = float(roc_auc_score(y_bin, merged["ft_text_p_up"])) if len(np.unique(y_bin)) >= 2 else 0.5
    hyb_auc = float(roc_auc_score(y_bin, merged["p_up"])) if len(np.unique(y_bin)) >= 2 else 0.5
    blend_auc = float(roc_auc_score(y_bin, merged["blend_score"])) if len(np.unique(y_bin)) >= 2 else 0.5

    zero_tau = bt_cfg.model_copy(update={"min_confidence_tau": 0.0})
    rows: list[dict[str, Any]] = []

    for lane_name, score_col in (
        ("BIST-BERT Alone (`ft_text_p_up`)", "ft_text_p_up"),
        ("Full Hybrid Alone (`p_up`)", "p_up"),
        ("Multimodal Blend (65% Hybrid + 35% BIST-BERT)", "blend_score"),
    ):
        for q, qlbl in ((0.02, "Top 2%"), (0.05, "Top 5%"), (0.10, "Top 10%")):
            parts = [
                grp.nlargest(max(1, int(math.ceil(len(grp) * q))), score_col)
                for _fid, grp in merged.groupby("fold_id", sort=True)
            ]
            sub = pd.concat(parts, ignore_index=True)
            hit15 = float(np.mean(sub["y_true"].to_numpy() == 1))
            hit10 = float(np.mean(sub["_hit_1pct"].to_numpy() > 0.5))
            bm, _ = m05.simulate_head_backtest(
                oof_df=sub.assign(p_up=1.0, p_down=0.0),
                ohlcv_df=ohlcv_df,
                horizon_bars=horizon_bars,
                cfg=zero_tau,
                eod_cap_time=eod_cap_time,
                ticker_bars=shared_bars,
            )
            rows.append(
                {
                    "lane": f"{lane_name} — {qlbl}",
                    "n_events": len(sub),
                    "hit_15": hit15,
                    "lift_15_pp": (hit15 - base_15) * 100.0,
                    "hit_10": hit10,
                    "lift_10_pp": (hit10 - base_10) * 100.0,
                    "n_trades": bm.n_trades,
                    "profit_factor": bm.profit_factor,
                    "total_return": bm.total_return,
                }
            )

    return FineTuneReport(
        head_name=head_name,
        model_name=model_name,
        n_oof_events=len(merged),
        base_hit_15=base_15,
        base_hit_10=base_10,
        ft_auc=ft_auc,
        hybrid_auc=hyb_auc,
        blend_auc=blend_auc,
        rows=rows,
    )


def format_finetune_markdown(report: FineTuneReport) -> str:
    lines: list[str] = []
    lines.append(f"# Paradigm #3 — BIST-Fine-Tuned Transformer (`{report.model_name}`) — `{report.head_name}`")
    lines.append("")
    lines.append(
        f"**OOF Events:** `{report.n_oof_events}` | "
        f"**Base (+1.5% / +1.0%):** `{report.base_hit_15:.2%} / {report.base_hit_10:.2%}`"
    )
    lines.append(
        f"**ROC-AUC:** `BIST-BERT={report.ft_auc:.3f}` | "
        f"`Full Hybrid={report.hybrid_auc:.3f}` | "
        f"**`Multimodal Blend={report.blend_auc:.3f}`**"
    )
    if report.rows:
        lines.append("")
        lines.append("| Lane | Events | Hit (+1.5%) | Lift (+1.5%) | Bot Hit (+1.0%) | Lift (+1.0%) | Trades | PF | Total Return |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in report.rows:
            pf = float(r["profit_factor"])
            pf_s = "inf" if math.isinf(pf) else f"{pf:.3f}"
            lines.append(
                f"| {r['lane']} | {r['n_events']} | **{r['hit_15']:.2%}** | {r['lift_15_pp']:+.2f} pp | "
                f"**{r['hit_10']:.2%}** | {r['lift_10_pp']:+.2f} pp | "
                f"{r['n_trades']} | {pf_s} | {r['total_return']:.2%} |"
            )
    lines.append("")
    return "\n".join(lines)


def save_finetune_report(report: FineTuneReport, output_dir: Path) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    md_path = out / "finetune_report.md"
    md_path.write_text(format_finetune_markdown(report), encoding="utf-8")
    return md_path
