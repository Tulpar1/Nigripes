"""Layer 4: Multi-Task Fine-Tuned Turkish Financial Transformer (BERTurk -> INT8 ONNX).

Trains a single compact Turkish encoder (`dbmdz/bert-base-turkish-cased`, ~110M params) jointly on:
  - Task A (55k+ Qwen-14B Teacher labels):
      5 regression heads (`llm_direction`, `llm_surprise`, `llm_materiality`, `llm_priced_in`, `llm_confidence`)
      + 1 binary head (`llm_is_catalyst`)
  - Task B (12.4k split-adjusted 101-stock real BIST 10-day outcomes, masked loss only where price label exists):
      `y_rally_10d` (binary: MFE >= +10%, Alpha >= +5%, MAE > -5%)
      `y_crash_10d` (binary: Ret <= -8%, Alpha <= -5%)
      `alpha_10d`   (Huber regression clipped to [-0.30, +0.30])

Strictly chronological Train / Val / Test split (zero look-ahead):
  - Train: <= 2025-06-30
  - Val  : 2025-07-01 .. 2025-12-31 (model selection & early stopping)
  - Test : >= 2026-01-01 (strictly untouched 2026 out-of-sample evaluation!)

After OOS evaluation, optionally exports FP32 -> Dynamic INT8 ONNX (~110 MB) + tokenizer files
for 100% offline .NET 10 (`Nigripes.Core`) inference with ZERO external API dependency.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

LLM_REG_COLS = ("llm_direction", "llm_surprise", "llm_materiality", "llm_priced_in", "llm_confidence")
LLM_REG_BOUNDS = ((-2.0, 2.0), (0.0, 3.0), (0.0, 3.0), (0.0, 2.0), (0.0, 3.0))
OUTPUT_NAMES = (
    "llm_direction",
    "llm_surprise",
    "llm_materiality",
    "llm_priced_in",
    "llm_confidence",
    "llm_is_catalyst_prob",
    "p_rally_10d",
    "p_crash_10d",
    "pred_alpha_10d",
)


@dataclass
class MultiTaskTrainConfig:
    model_name: str = "dbmdz/bert-base-turkish-cased"
    max_length: int = 256
    batch_size: int = 64
    eval_batch_size: int = 128
    epochs: int = 4
    lr_backbone: float = 3e-5
    lr_head: float = 3e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.10
    dropout: float = 0.15
    price_loss_weight: float = 2.0
    val_start: str = "2025-07-01"
    test_start: str = "2026-01-01"
    seed: int = 42


class MultiTaskBistBert(nn.Module):
    """Single-encoder Multi-Task Transformer emitting a 9-element vector for clean ONNX export."""

    def __init__(self, model_name: str, dropout: float = 0.15) -> None:
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name, config=self.config)
        h = int(self.config.hidden_size)
        self.drop = nn.Dropout(dropout)
        # 5 LLM reg + 1 LLM catalyst logit + 1 rally logit + 1 crash logit + 1 alpha reg = 9 outputs
        self.head = nn.Sequential(
            nn.Linear(h, h // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h // 2, 9),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Mean pooling over non-padding tokens (more stable than [CLS] on Turkish KAP disclosures)
        mask = attention_mask.unsqueeze(-1).type_as(out.last_hidden_state)
        pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return self.head(self.drop(pooled))


class OnnxInferenceWrapper(nn.Module):
    """Wraps MultiTaskBistBert with sigmoid/clamping baked into the ONNX graph for direct C# serving."""

    def __init__(self, base: MultiTaskBistBert) -> None:
        super().__init__()
        self.base = base

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        raw = self.base(input_ids, attention_mask)
        d_dir = torch.clamp(raw[:, 0:1], -2.0, 2.0)
        d_sur = torch.clamp(raw[:, 1:2], 0.0, 3.0)
        d_mat = torch.clamp(raw[:, 2:3], 0.0, 3.0)
        d_pin = torch.clamp(raw[:, 3:4], 0.0, 2.0)
        d_cnf = torch.clamp(raw[:, 4:5], 0.0, 3.0)
        p_cat = torch.sigmoid(raw[:, 5:6])
        p_ral = torch.sigmoid(raw[:, 6:7])
        p_crs = torch.sigmoid(raw[:, 7:8])
        a_10d = torch.clamp(raw[:, 8:9], -0.30, 0.30)
        return torch.cat([d_dir, d_sur, d_mat, d_pin, d_cnf, p_cat, p_ral, p_crs, a_10d], dim=1)


class NewsMultiTaskDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer: Any, max_length: int = 256) -> None:
        self.texts = df["text"].astype(str).tolist()
        self.tokenizer = tokenizer
        self.max_length = int(max_length)

        self.llm_reg = df[list(LLM_REG_COLS)].fillna(0.0).to_numpy(dtype=np.float32)
        self.llm_cat = (df["llm_is_catalyst"].fillna(0.0).to_numpy(dtype=np.float32) >= 0.5).astype(np.float32)
        self.has_llm = df["has_llm"].fillna(0).to_numpy(dtype=np.float32)

        self.y_rally = df["y_rally_10d"].fillna(0.0).to_numpy(dtype=np.float32)
        self.y_crash = df["y_crash_10d"].fillna(0.0).to_numpy(dtype=np.float32)
        self.alpha_10d = np.clip(df["alpha_10d"].fillna(0.0).to_numpy(dtype=np.float32), -0.30, 0.30)
        self.has_price = df["has_price"].fillna(0).to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "text": self.texts[idx],
            "llm_reg": self.llm_reg[idx],
            "llm_cat": self.llm_cat[idx],
            "has_llm": self.has_llm[idx],
            "y_rally": self.y_rally[idx],
            "y_crash": self.y_crash[idx],
            "alpha_10d": self.alpha_10d[idx],
            "has_price": self.has_price[idx],
        }


def _make_collate(tokenizer: Any, max_length: int):
    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        enc = tokenizer(
            [b["text"] for b in batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "llm_reg": torch.tensor(np.stack([b["llm_reg"] for b in batch]), dtype=torch.float32),
            "llm_cat": torch.tensor([b["llm_cat"] for b in batch], dtype=torch.float32),
            "has_llm": torch.tensor([b["has_llm"] for b in batch], dtype=torch.float32),
            "y_rally": torch.tensor([b["y_rally"] for b in batch], dtype=torch.float32),
            "y_crash": torch.tensor([b["y_crash"] for b in batch], dtype=torch.float32),
            "alpha_10d": torch.tensor([b["alpha_10d"] for b in batch], dtype=torch.float32),
            "has_price": torch.tensor([b["has_price"] for b in batch], dtype=torch.float32),
        }

    return collate


def compute_multitask_loss(
    logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
    price_weight: float = 2.0,
    pos_weight_rally: float = 4.0,
    pos_weight_crash: float = 5.0,
) -> torch.Tensor:
    device = logits.device
    has_llm = batch["has_llm"].to(device)
    has_price = batch["has_price"].to(device)

    # Task A: 5 LLM regression heads (SmoothL1) + 1 Catalyst BCE
    huber = nn.SmoothL1Loss(reduction="none", beta=0.5)
    bce_none = nn.BCEWithLogitsLoss(reduction="none")

    loss_llm_reg = huber(logits[:, :5], batch["llm_reg"].to(device)).mean(dim=1)
    loss_llm_cat = bce_none(logits[:, 5], batch["llm_cat"].to(device))
    llm_denom = has_llm.sum().clamp(min=1.0)
    loss_llm = ((loss_llm_reg + 0.8 * loss_llm_cat) * has_llm).sum() / llm_denom

    # Task B: Real 10-day BIST Rally + Crash (class-balanced BCE) + Alpha (Huber)
    pw_r = torch.tensor(pos_weight_rally, device=device)
    pw_c = torch.tensor(pos_weight_crash, device=device)
    loss_rally = nn.functional.binary_cross_entropy_with_logits(
        logits[:, 6], batch["y_rally"].to(device), pos_weight=pw_r, reduction="none"
    )
    loss_crash = nn.functional.binary_cross_entropy_with_logits(
        logits[:, 7], batch["y_crash"].to(device), pos_weight=pw_c, reduction="none"
    )
    loss_alpha = huber(logits[:, 8], batch["alpha_10d"].to(device)) * 5.0

    p_sum = has_price.sum()
    if p_sum > 0:
        loss_price = ((loss_rally + loss_crash + loss_alpha) * has_price).sum() / p_sum
        return loss_llm + price_weight * loss_price
    return loss_llm


@torch.no_grad()
def predict_dataframe(
    model: MultiTaskBistBert,
    df: pd.DataFrame,
    tokenizer: Any,
    cfg: MultiTaskTrainConfig,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    ds = NewsMultiTaskDataset(df, tokenizer, max_length=cfg.max_length)
    dl = DataLoader(ds, batch_size=cfg.eval_batch_size, shuffle=False, num_workers=2, collate_fn=_make_collate(tokenizer, cfg.max_length))
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    preds = []
    for batch in dl:
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            raw = model(ids, mask)
        raw = raw.float().cpu().numpy()
        # Apply exact output activations matching OnnxInferenceWrapper
        out = np.empty_like(raw)
        for j, (lo, hi) in enumerate(LLM_REG_BOUNDS):
            out[:, j] = np.clip(raw[:, j], lo, hi)
        for j in (5, 6, 7):
            out[:, j] = 1.0 / (1.0 + np.exp(-np.clip(raw[:, j], -20.0, 20.0)))
        out[:, 8] = np.clip(raw[:, 8], -0.30, 0.30)
        preds.append(out)
    return np.vstack(preds) if preds else np.zeros((0, 9), dtype=np.float32)


def evaluate_predictions(df: pd.DataFrame, preds: np.ndarray, split_name: str) -> dict[str, float]:
    metrics: dict[str, float] = {"n_rows": float(len(df))}
    m_llm = df["has_llm"].to_numpy() > 0.5
    if m_llm.sum() > 20:
        for j, col in enumerate(LLM_REG_COLS):
            yt = df.loc[m_llm, col].to_numpy(dtype=np.float64)
            yp = preds[m_llm, j]
            metrics[f"{col}_rho"] = float(spearmanr(yt, yp).statistic) if (np.std(yt) > 0 and np.std(yp) > 0) else 0.0
        yb = (df.loc[m_llm, "llm_is_catalyst"].to_numpy() >= 0.5).astype(int)
        if len(np.unique(yb)) == 2:
            metrics["llm_is_catalyst_auc"] = float(roc_auc_score(yb, preds[m_llm, 5]))

    m_p = df["has_price"].to_numpy() > 0.5
    if m_p.sum() > 20:
        p_df = df.loc[m_p].reset_index(drop=True)
        p_pr = preds[m_p]
        if p_df["y_rally_10d"].nunique() == 2:
            metrics["rally_auc_all"] = float(roc_auc_score(p_df["y_rally_10d"], p_pr[:, 6]))
        if p_df["y_crash_10d"].nunique() == 2:
            metrics["crash_auc_all"] = float(roc_auc_score(p_df["y_crash_10d"], p_pr[:, 7]))
        metrics["alpha_rho_all"] = float(spearmanr(p_df["alpha_10d"], p_pr[:, 8]).statistic)

        m_non30 = (p_df["is_top30"].to_numpy() == 0) & (p_df["is_limit_locked"].to_numpy() == 0)
        if m_non30.sum() > 30:
            sub = p_df.loc[m_non30]
            pr_sub = p_pr[m_non30]
            if sub["y_rally_10d"].nunique() == 2:
                metrics["rally_auc_non30"] = float(roc_auc_score(sub["y_rally_10d"], pr_sub[:, 6]))
            if sub["y_crash_10d"].nunique() == 2:
                metrics["crash_auc_non30"] = float(roc_auc_score(sub["y_crash_10d"], pr_sub[:, 7]))
            # Top 5% & Top 2% Non-TOP30 Rally PnL
            for q_tag, q in (("top5", 0.95), ("top2", 0.98)):
                thr = float(np.quantile(pr_sub[:, 6], q))
                sel = sub[pr_sub[:, 6] >= thr]
                if len(sel) > 0:
                    pnl = sel["trail_net_ret"].to_numpy(dtype=np.float64)
                    w, l = pnl[pnl > 0].sum(), abs(pnl[pnl <= 0].sum())
                    metrics[f"non30_{q_tag}_n"] = float(len(sel))
                    metrics[f"non30_{q_tag}_pf"] = float(w / l) if l > 0 else 99.0
                    metrics[f"non30_{q_tag}_avg_net"] = float(pnl.mean())
                    metrics[f"non30_{q_tag}_alpha10d"] = float(sel["alpha_10d"].mean())

    print(f"\n=== [{split_name}] METRICS ===")
    for k, v in metrics.items():
        print(f"  {k:24s}: {v:.4f}")
    return metrics


def export_int8_onnx(
    model: MultiTaskBistBert,
    tokenizer: Any,
    output_dir: Path,
    max_length: int = 256,
) -> dict[str, str]:
    """Export MultiTaskBistBert to dynamic INT8 ONNX (~110 MB) + tokenizer for offline C# serving."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    output_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = output_dir / "_multitask_bist_bert_fp32.onnx"
    int8_path = output_dir / "multitask_bist_bert_int8.onnx"

    wrapper = OnnxInferenceWrapper(model).eval().cpu()
    dummy_ids = torch.ones((1, 64), dtype=torch.long)
    dummy_mask = torch.ones((1, 64), dtype=torch.long)

    print(f"[export] Exporting FP32 ONNX -> {fp32_path} ...")
    torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["predictions"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "predictions": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    print(f"[export] Quantizing dynamically to INT8 -> {int8_path} ...")
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )
    fp32_path.unlink(missing_ok=True)

    tok_dir = output_dir / "tokenizer"
    tokenizer.save_pretrained(str(tok_dir))

    meta = {
        "model_name": model.config._name_or_path,
        "max_length": int(max_length),
        "output_names": list(OUTPUT_NAMES),
        "int8_size_mb": round(int8_path.stat().st_size / 1e6, 2),
    }
    meta_path = output_dir / "multitask_manifest.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[export] Ready: {int8_path} ({meta['int8_size_mb']} MB) + tokenizer/")
    return {"onnx_int8": str(int8_path), "manifest": str(meta_path), "tokenizer_dir": str(tok_dir)}


def train_multitask_transformer(
    dataset_path: str | Path,
    output_dir: str | Path,
    cfg: MultiTaskTrainConfig | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    cfg = cfg or MultiTaskTrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[train] Device: {device} ({gpu_name}) | Backbone: {cfg.model_name}")

    df = pd.read_parquet(dataset_path)
    df["published_at_utc"] = pd.to_datetime(df["published_at_utc"], utc=True)
    df = df.sort_values("published_at_utc", kind="mergesort").reset_index(drop=True)

    val_ts = pd.Timestamp(cfg.val_start, tz="UTC")
    test_ts = pd.Timestamp(cfg.test_start, tz="UTC")
    purge_gap = pd.Timedelta(days=15)

    train_df = df[df["published_at_utc"] < (val_ts - purge_gap)].reset_index(drop=True)
    val_df = df[(df["published_at_utc"] >= val_ts) & (df["published_at_utc"] < (test_ts - purge_gap))].reset_index(drop=True)
    test_df = df[df["published_at_utc"] >= test_ts].reset_index(drop=True)
    print(
        f"[train] Splits (15d purged): Train={len(train_df):,} (price={int(train_df['has_price'].sum()):,}) | "
        f"Val={len(val_df):,} (price={int(val_df['has_price'].sum()):,}) | "
        f"Test 2026={len(test_df):,} (price={int(test_df['has_price'].sum()):,})"
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    train_ds = NewsMultiTaskDataset(train_df, tokenizer, max_length=cfg.max_length)
    train_dl = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        collate_fn=_make_collate(tokenizer, cfg.max_length),
    )

    model = MultiTaskBistBert(cfg.model_name, dropout=cfg.dropout).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": cfg.lr_backbone},
            {"params": model.head.parameters(), "lr": cfg.lr_head},
        ],
        weight_decay=cfg.weight_decay,
    )
    total_steps = len(train_dl) * cfg.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * cfg.warmup_ratio), total_steps)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    best_score = -1e9
    best_state: dict[str, torch.Tensor] | None = None

    for ep in range(1, cfg.epochs + 1):
        ep_t0 = time.time()
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_dl, 1):
            optimizer.zero_grad(set_to_none=True)
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(ids, mask)
                loss = compute_multitask_loss(logits, batch, price_weight=cfg.price_loss_weight)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        val_preds = predict_dataframe(model, val_df, tokenizer, cfg, device)
        val_m = evaluate_predictions(val_df, val_preds, f"Epoch {ep} VAL (loss={running_loss/len(train_dl):.4f}, {time.time()-ep_t0:.1f}s)")
        # Composite selection score: NLP fidelity + Real 10d Rally/Crash AUC
        sel_score = (
            val_m.get("llm_direction_rho", 0.0)
            + val_m.get("llm_is_catalyst_auc", 0.5)
            + 1.5 * val_m.get("rally_auc_non30", val_m.get("rally_auc_all", 0.5))
            + 1.5 * val_m.get("crash_auc_all", 0.5)
        )
        if sel_score > best_score:
            best_score = sel_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  >>> New best checkpoint at epoch {ep} (sel_score={sel_score:.4f})")

    if best_state is not None:
        model.load_state_dict(best_state)

    # Final untouched 2026 OOS evaluation
    val_preds = predict_dataframe(model, val_df, tokenizer, cfg, device)
    test_preds = predict_dataframe(model, test_df, tokenizer, cfg, device)
    val_metrics = evaluate_predictions(val_df, val_preds, "BEST VAL (2025 H2)")
    test_metrics = evaluate_predictions(test_df, test_preds, "UNTOUCHED OOS TEST (2026)")

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Save 2025 H2 + 2026 OOS predictions CSV for downstream Kaplan/Event backtesting
    oos_df = pd.concat([val_df.assign(split="val_2025h2"), test_df.assign(split="test_2026")], ignore_index=True)
    oos_preds = np.vstack([val_preds, test_preds])
    for j, col in enumerate(OUTPUT_NAMES):
        oos_df[f"pred_{col}"] = oos_preds[:, j].astype(np.float32)
    keep_cols = [
        c for c in (
            "split", "news_id", "ticker", "published_at_utc", "entry_date", "source", "disclosureClass",
            "is_top30", "is_limit_locked", "has_price", "y_rally_10d", "y_crash_10d", "alpha_10d", "ret_10d", "trail_net_ret", "title"
        ) if c in oos_df.columns
    ] + [f"pred_{c}" for c in OUTPUT_NAMES]
    oos_csv = out_root / "multitask_bist_bert_oos_preds.csv"
    oos_df[keep_cols].to_csv(oos_csv, index=False, encoding="utf-8")

    # Save PyTorch weights before ONNX export + export Dynamic INT8 ONNX + Tokenizer
    torch.save(model.state_dict(), out_root / "best_multitask_bist_bert.pt")
    onnx_info = export_int8_onnx(model, tokenizer, out_root, max_length=cfg.max_length)

    report = {
        "gpu": gpu_name,
        "elapsed_sec": round(time.time() - t0, 1),
        "val_metrics": val_metrics,
        "test_2026_metrics": test_metrics,
        "oos_csv": str(oos_csv),
        "onnx": onnx_info,
    }
    (out_root / "multitask_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Total training + INT8 ONNX export finished in {report['elapsed_sec']}s!")
    return report

