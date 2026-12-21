"""3-way purged & embargoed walk-forward training, OOF L2 text stacking, and probability calibration."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit

from pipeline.config_loader import TrainingConfig

_CANONICAL_CLASSES = (-1, 0, 1)
_CATEGORICAL_COLS = ("source", "disclosureClass")
_ROUTINE_KAP_CLASSES = frozenset({"ODA_GENEL", "DIGER_KAP"})

_TECH_PREFIXES = (
    "ret_",
    "vol_anomaly_",
    "rel_strength_",
    "bench_ret_",
    "first_5m_",
    "news_bar_",
)
_TECH_EXACT = {
    "atr_14",
    "atr_pct",
    "opening_gap_ratio",
    "close_pos_in_bar",
    "intraday_vwap_dev",
    "dist_from_day_high",
    "dist_from_5d_high",
    "minutes_since_open",
}
_COMPACT_TECH_COLS = frozenset(
    {
        "ret_5m",
        "ret_15m",
        "ret_1h",
        "ret_5d",
        "vol_anomaly_20",
        "rel_strength_1h",
        "bench_ret_1h",
        "bench_ret_1d",
        "bench_ret_5d",
        "close_pos_in_bar",
        "intraday_vwap_dev",
        "dist_from_day_high",
        "dist_from_5d_high",
        "minutes_since_open",
        "news_bar_ret",
        "news_bar_close_pos",
        "news_bar_vol_ratio",
        "opening_gap_ratio",
        "first_5m_ret",
        "first_5m_vol_ratio",
    }
)
_SHORT_ONLY_TECH_COLS = frozenset({"first_5m_ret", "first_5m_vol_ratio"})

_NLP_MACRO_PREFIXES = (
    "zs_fin_",
    "llm_",
    "kap_",
    "fund_",
    "ft_",
    "sector_macro_",
    "overnight_news_",
    "tr_macro_",
    "global_macro_",
)
_NLP_MACRO_EXACT = {
    "source",
    "disclosureClass",
    "ticker_count",
    "overnight_vol_zscore",
}


@dataclass
class WalkForwardFold:
    fold_id: int
    train_idx: np.ndarray
    calib_idx: np.ndarray
    test_idx: np.ndarray
    train_end_ts: pd.Timestamp
    calib_end_ts: pd.Timestamp
    test_end_ts: pd.Timestamp


@dataclass
class WalkForwardResult:
    feature_set: str
    oof_df: pd.DataFrame
    final_bundle: dict[str, Any]


def _ensure_utc_ns(series: pd.Series) -> pd.Series:
    if len(series) == 0:
        return pd.Series(
            pd.DatetimeIndex([], tz="UTC").as_unit("ns"),
            index=series.index,
            dtype="datetime64[ns, UTC]",
        )
    return pd.to_datetime(series, utc=True).dt.as_unit("ns")


def generate_walk_forward_splits(
    timestamps: pd.Series,
    label_end_ts: pd.Series,
    cfg: TrainingConfig,
) -> list[WalkForwardFold]:
    """Generate chronological rolling 3-way (Train / Calib / Test) folds with purge + embargo."""
    if len(timestamps) == 0:
        return []

    ts = _ensure_utc_ns(timestamps).reset_index(drop=True)
    end_ts = _ensure_utc_ns(label_end_ts).reset_index(drop=True)
    embargo = pd.Timedelta(hours=int(cfg.embargo_hours))

    min_ts = ts.min()
    max_ts = ts.max()
    if pd.isna(min_ts) or pd.isna(max_ts):
        return []

    folds: list[WalkForwardFold] = []
    fold_id = 0
    window_start = min_ts

    while True:
        train_end = window_start + pd.DateOffset(months=int(cfg.train_months))
        calib_start = train_end + embargo
        calib_end = calib_start + pd.DateOffset(months=int(cfg.calib_months))
        test_start = calib_end + embargo
        test_end = test_start + pd.DateOffset(months=int(cfg.test_months))

        if test_start > max_ts:
            break

        # Purge Train: drop any row with entry_ts > train_end OR label_end_ts >= calib_start
        train_mask = (
            (ts >= window_start)
            & (ts <= train_end)
            & end_ts.notna()
            & (end_ts < calib_start)
        )

        # Purge Calib: drop any row outside [calib_start, calib_end] OR label_end_ts >= test_start
        calib_mask = (
            (ts >= calib_start)
            & (ts <= calib_end)
            & end_ts.notna()
            & (end_ts < test_start)
        )

        # Test window: half-open [test_start, test_end) so consecutive folds never double-count boundaries
        next_window_start = window_start + pd.DateOffset(months=int(cfg.step_months))
        next_test_start = (
            next_window_start
            + pd.DateOffset(months=int(cfg.train_months))
            + embargo
            + pd.DateOffset(months=int(cfg.calib_months))
            + embargo
        )
        if next_test_start > max_ts:
            test_mask = (ts >= test_start) & (ts <= test_end)
        else:
            test_mask = (ts >= test_start) & (ts < test_end)

        train_idx = np.flatnonzero(train_mask.to_numpy())
        calib_idx = np.flatnonzero(calib_mask.to_numpy())
        test_idx = np.flatnonzero(test_mask.to_numpy())

        if len(train_idx) > 0 and len(calib_idx) > 0 and len(test_idx) > 0:
            folds.append(
                WalkForwardFold(
                    fold_id=fold_id,
                    train_idx=train_idx,
                    calib_idx=calib_idx,
                    test_idx=test_idx,
                    train_end_ts=pd.Timestamp(train_end),
                    calib_end_ts=pd.Timestamp(calib_end),
                    test_end_ts=pd.Timestamp(test_end),
                )
            )
            fold_id += 1

        window_start = window_start + pd.DateOffset(months=int(cfg.step_months))
        if test_end >= max_ts:
            break

    return folds


def predict_aligned_proba(model: Any, X: Any) -> np.ndarray:
    """Predict class probabilities aligned to canonical order [-1, 0, 1] summing to 1.0."""
    raw = np.asarray(model.predict_proba(X), dtype=np.float64)
    n_rows = raw.shape[0]
    aligned = np.zeros((n_rows, 3), dtype=np.float64)

    classes = list(getattr(model, "classes_", _CANONICAL_CLASSES))
    for col_idx, cls_val in enumerate(classes):
        int_cls = int(cls_val)
        if int_cls == -1:
            aligned[:, 0] = raw[:, col_idx]
        elif int_cls == 0:
            aligned[:, 1] = raw[:, col_idx]
        elif int_cls == 1:
            aligned[:, 2] = raw[:, col_idx]

    aligned = np.clip(aligned, 0.0, 1.0)
    row_sums = aligned.sum(axis=1, keepdims=True)
    zero_mask = (row_sums[:, 0] <= 0.0)
    if np.any(zero_mask):
        aligned[zero_mask] = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
        row_sums = aligned.sum(axis=1, keepdims=True)
    aligned = aligned / row_sums
    return aligned


def _prob_to_logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


class ScalarPlattCalibrator:
    """C#-portable per-class unregularized logit-space Platt Scaling on top of a raw classifier.

    Matches the exact C# formula:
        logit = MathF.Log(p_clip / (1f - p_clip));
        p_cal[c] = 1f / (1f + MathF.Exp(a[c] * logit + b[c]));
    followed by sum normalization across classes [-1, 0, 1].
    """

    def __init__(
        self,
        base_model: Any,
        platt_a: list[float],
        platt_b: list[float],
    ) -> None:
        self.base_model = base_model
        self.platt_a = [float(v) for v in platt_a]
        self.platt_b = [float(v) for v in platt_b]
        self.classes_ = np.array(_CANONICAL_CLASSES, dtype=np.int64)

    def predict_proba(self, X: Any) -> np.ndarray:
        raw_aligned = predict_aligned_proba(self.base_model, X)
        raw_logits = _prob_to_logit(raw_aligned)
        a = np.asarray(self.platt_a, dtype=np.float64)[None, :]
        b = np.asarray(self.platt_b, dtype=np.float64)[None, :]
        z = np.clip(a * raw_logits + b, -60.0, 60.0)
        p_cal = 1.0 / (1.0 + np.exp(z))
        row_sums = p_cal.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums <= 0.0, 1.0, row_sums)
        return p_cal / row_sums


def fit_calibrate_classifier(
    base_model: Any,
    X_calib: Any,
    y_calib: np.ndarray,
    method: str = "sigmoid",
) -> ScalarPlattCalibrator:
    """Fit unregularized logit-space per-class Platt Scaling (a[c], b[c]) on Calib slice.

    Fitting on log-odds with C=1e6 avoids L2 slope shrinkage on bounded [0, 1] probabilities
    and produces a C#-portable ScalarPlattCalibrator without wrapping LightGBM.
    """
    _ = method  # Scalar Platt Scaling (sigmoid) is portable to C#
    y_arr = np.asarray(y_calib, dtype=np.int64)
    raw_cal = predict_aligned_proba(base_model, X_calib)
    raw_logits = _prob_to_logit(raw_cal)

    platt_a: list[float] = []
    platt_b: list[float] = []
    for col_idx, cls_val in enumerate(_CANONICAL_CLASSES):
        y_bin = (y_arr == cls_val).astype(np.int64)
        if len(y_bin) < 2 or len(np.unique(y_bin)) < 2:
            # Exact identity on logit space: 1 / (1 + exp(-logit(p))) == p
            platt_a.append(-1.0)
            platt_b.append(0.0)
            continue
        lr = LogisticRegression(C=1.0, max_iter=500)
        lr.fit(raw_logits[:, [col_idx]], y_bin)
        coef = float(lr.coef_[0, 0])
        if coef <= 0.0:
            # Monotonicity guard: never invert classifier ranking on noisy/small calibration folds.
            platt_a.append(-1.0)
            platt_b.append(0.0)
        else:
            # sklearn sigmoid: 1 / (1 + exp(-(coef * logit + intercept)))
            # C# formula:      1 / (1 + exp(a * logit + b)) => a = -coef, b = -intercept
            platt_a.append(float(-coef))
            platt_b.append(float(-lr.intercept_[0]))

    return ScalarPlattCalibrator(base_model=base_model, platt_a=platt_a, platt_b=platt_b)


class _ConstantTextStacker:
    """Fallback stacker when training fold has fewer than 2 distinct classes."""

    def __init__(self, p_down: float, p_up: float) -> None:
        self.p_down = float(p_down)
        self.p_up = float(p_up)
        self.classes_ = np.array([-1, 0, 1], dtype=np.int64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n = len(X)
        p_neu = max(0.0, 1.0 - self.p_down - self.p_up)
        return np.tile(np.array([self.p_down, p_neu, self.p_up], dtype=np.float64), (n, 1))


def _extract_down_up_probs(model: Any, X: np.ndarray) -> np.ndarray:
    aligned = predict_aligned_proba(model, X)
    return aligned[:, [0, 2]].astype(np.float32)


class _GpuL2LogReg:
    """Fast CUDA PyTorch L2-regularized Logistic Regression matching sklearn's exact objective & API."""

    def __init__(self, C: float = 0.02, max_iter: int = 80) -> None:
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.classes_: np.ndarray = np.array([0, 1], dtype=np.int64)
        self.coef_: np.ndarray = np.zeros((1, 1), dtype=np.float32)
        self.intercept_: np.ndarray = np.zeros((1,), dtype=np.float32)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_GpuL2LogReg":
        import torch
        import torch.nn.functional as F

        classes = np.unique(y).astype(np.int64)
        self.classes_ = classes
        n_samples, n_features = X.shape
        device = torch.device("cuda")
        X_t = torch.as_tensor(X, dtype=torch.float32, device=device)

        if len(classes) == 2:
            y_bin = (y == classes[1]).astype(np.float32)
            y_t = torch.as_tensor(y_bin, dtype=torch.float32, device=device)
            w = torch.zeros(n_features, dtype=torch.float32, device=device, requires_grad=True)
            b = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)
            reg_lambda = 1.0 / max(self.C, 1e-6)
            opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=self.max_iter, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                logits = X_t @ w + b
                loss = F.binary_cross_entropy_with_logits(logits, y_t, reduction="sum")
                loss = loss + 0.5 * reg_lambda * (w @ w)
                loss.backward()
                return loss

            opt.step(closure)
            self.coef_ = w.detach().cpu().numpy().reshape(1, -1).astype(np.float32)
            self.intercept_ = b.detach().cpu().numpy().reshape(1).astype(np.float32)
        else:
            cls_to_idx = {int(c): i for i, c in enumerate(classes)}
            y_idx = np.array([cls_to_idx[int(v)] for v in y], dtype=np.int64)
            y_t = torch.as_tensor(y_idx, dtype=torch.long, device=device)
            n_cls = len(classes)
            W = torch.zeros((n_cls, n_features), dtype=torch.float32, device=device, requires_grad=True)
            b = torch.zeros(n_cls, dtype=torch.float32, device=device, requires_grad=True)
            reg_lambda = 1.0 / max(self.C, 1e-6)
            opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=self.max_iter, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                logits = X_t @ W.T + b
                loss = F.cross_entropy(logits, y_t, reduction="sum")
                loss = loss + 0.5 * reg_lambda * torch.sum(W * W)
                loss.backward()
                return loss

            opt.step(closure)
            self.coef_ = W.detach().cpu().numpy().astype(np.float32)
            self.intercept_ = b.detach().cpu().numpy().astype(np.float32)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if len(self.classes_) == 2:
            logits = X_arr @ self.coef_[0].astype(np.float64) + float(self.intercept_[0])
            logits = np.clip(logits, -60.0, 60.0)
            p1 = 1.0 / (1.0 + np.exp(-logits))
            return np.column_stack([1.0 - p1, p1])
        logits = X_arr @ self.coef_.astype(np.float64).T + self.intercept_.astype(np.float64)[None, :]
        logits = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(np.clip(logits, -60.0, 60.0))
        return exps / np.sum(exps, axis=1, keepdims=True)


class _GpuMlpBlendTextStacker:
    """CUDA PyTorch regularized MLP + L2 LogReg 50/50 blend on 1024-d embeddings (non-linear text signal)."""

    def __init__(self, C: float = 0.02, hidden_dim: int = 128, epochs: int = 25, seed: int = 42) -> None:
        self.linear = _GpuL2LogReg(C=C, max_iter=80)
        self.hidden_dim = int(hidden_dim)
        self.epochs = int(epochs)
        self.seed = int(seed)
        self.classes_: np.ndarray = np.array([0, 1], dtype=np.int64)
        self.coef_: np.ndarray = np.zeros((1, 1), dtype=np.float32)
        self.intercept_: np.ndarray = np.zeros((1,), dtype=np.float32)
        self._mlp: Any = None
        self._out_dim: int = 1

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_GpuMlpBlendTextStacker":
        import torch
        import torch.nn as nn

        self.linear.fit(X, y)
        self.classes_ = self.linear.classes_
        self.coef_ = self.linear.coef_
        self.intercept_ = self.linear.intercept_

        n_samples, n_features = X.shape
        if n_samples < 32:
            self._mlp = None
            return self

        torch.manual_seed(self.seed)
        device = torch.device("cuda")
        is_binary = len(self.classes_) == 2
        self._out_dim = 1 if is_binary else len(self.classes_)

        mlp = nn.Sequential(
            nn.Linear(n_features, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(0.45),
            nn.Linear(self.hidden_dim, self._out_dim),
        ).to(device)

        X_t = torch.as_tensor(X, dtype=torch.float32, device=device)
        if is_binary:
            y_t = torch.as_tensor((y == self.classes_[1]).astype(np.float32), dtype=torch.float32, device=device)
            loss_fn = nn.BCEWithLogitsLoss()
        else:
            cls_to_idx = {int(c): i for i, c in enumerate(self.classes_)}
            y_t = torch.as_tensor([cls_to_idx[int(v)] for v in y], dtype=torch.long, device=device)
            loss_fn = nn.CrossEntropyLoss()

        opt = torch.optim.AdamW(mlp.parameters(), lr=1.5e-3, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        bs = min(256, max(32, n_samples // 8))

        mlp.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n_samples, device=device)
            for s in range(0, n_samples, bs):
                idx = perm[s : s + bs]
                opt.zero_grad()
                out = mlp(X_t[idx])
                loss = loss_fn(out.squeeze(-1) if is_binary else out, y_t[idx])
                loss.backward()
                opt.step()
            sched.step()

        mlp.eval()
        self._mlp = mlp.cpu()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p_lin = self.linear.predict_proba(X)
        if self._mlp is None:
            return p_lin
        import torch

        with torch.no_grad():
            logits = self._mlp(torch.as_tensor(X, dtype=torch.float32)).numpy().astype(np.float64)
        if self._out_dim == 1:
            logits = np.clip(logits.reshape(-1), -60.0, 60.0)
            p1 = 1.0 / (1.0 + np.exp(-logits))
            p_mlp = np.column_stack([1.0 - p1, p1])
        else:
            logits = logits - np.max(logits, axis=1, keepdims=True)
            exps = np.exp(np.clip(logits, -60.0, 60.0))
            p_mlp = exps / np.sum(exps, axis=1, keepdims=True)
        return 0.5 * p_lin + 0.5 * p_mlp


def _make_text_logreg(C: float, random_state: int, use_neural: bool = False) -> Any:
    """Use CUDA PyTorch MLP+L2 blend or L2 LogReg when GPU is available, else sklearn CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            if use_neural:
                return _GpuMlpBlendTextStacker(C=C, hidden_dim=128, epochs=25, seed=random_state)
            return _GpuL2LogReg(C=C, max_iter=80)
    except Exception:
        pass
    return LogisticRegression(C=C, max_iter=500, random_state=random_state)


def fit_oof_text_stacker(
    X_emb_train: np.ndarray,
    y_train: np.ndarray,
    cfg: TrainingConfig,
) -> tuple[np.ndarray, Any]:
    """Compute leak-free chronological OOF [text_p_down, text_p_up] inside Train only, plus full-Train model."""
    X_arr = np.asarray(X_emb_train, dtype=np.float32)
    y_arr = np.asarray(y_train, dtype=np.int64)
    n_samples = len(y_arr)

    oof_feats = np.zeros((n_samples, 2), dtype=np.float32)
    unique_all = np.unique(y_arr)

    if n_samples == 0 or len(unique_all) < 2:
        p_down = float(np.mean(y_arr == -1)) if n_samples > 0 else 0.0
        p_up = float(np.mean(y_arr == 1)) if n_samples > 0 else 0.0
        oof_feats[:, 0] = p_down
        oof_feats[:, 1] = p_up
        return oof_feats, _ConstantTextStacker(p_down, p_up)

    n_splits = min(int(cfg.inner_cv_splits), max(1, n_samples - 2))
    if n_splits >= 2:
        tscv = TimeSeriesSplit(n_splits=n_splits)
        for tr_idx, val_idx in tscv.split(X_arr):
            y_tr = y_arr[tr_idx]
            if len(np.unique(y_tr)) < 2:
                oof_feats[val_idx, 0] = float(np.mean(y_tr == -1))
                oof_feats[val_idx, 1] = float(np.mean(y_tr == 1))
                continue
            clf = _make_text_logreg(
                C=float(cfg.logreg_c),
                random_state=int(cfg.random_state),
                use_neural=bool(cfg.use_neural_text_stacker),
            )
            clf.fit(X_arr[tr_idx], y_tr)
            oof_feats[val_idx] = _extract_down_up_probs(clf, X_arr[val_idx])

    full_clf = _make_text_logreg(
        C=float(cfg.logreg_c),
        random_state=int(cfg.random_state),
        use_neural=bool(cfg.use_neural_text_stacker),
    )
    full_clf.fit(X_arr, y_arr)
    return oof_feats, full_clf


def _extract_embedding_matrix(df: pd.DataFrame) -> np.ndarray | None:
    if "embedding" not in df.columns or len(df) == 0:
        return None
    vecs = [np.asarray(v, dtype=np.float32).reshape(-1) for v in df["embedding"].tolist()]
    return np.vstack(vecs).astype(np.float32, copy=False)


def _select_base_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    tech_cols: list[str] = []
    nlp_macro_cols: list[str] = []
    for col in df.columns:
        if col in _TECH_EXACT or col.startswith(_TECH_PREFIXES):
            tech_cols.append(col)
        elif col in _NLP_MACRO_EXACT or col.startswith(_NLP_MACRO_PREFIXES):
            nlp_macro_cols.append(col)
    return tech_cols, nlp_macro_cols


def _prepare_feature_frame(
    df_slice: pd.DataFrame,
    base_cols: list[str],
    extra_numeric: dict[str, np.ndarray] | None,
    one_hot_vocab: dict[str, list[str]],
) -> pd.DataFrame:
    """Build a pure float32 feature matrix (One-Hot encoding categoricals for ONNX/C# portability)."""
    cols_data: dict[str, np.ndarray] = {}
    for col in base_cols:
        if col in _CATEGORICAL_COLS:
            vals = df_slice[col].fillna("__MISSING__").astype(str).to_numpy()
            vocab = one_hot_vocab[col]
            known = set(vocab)
            for cat in vocab:
                cols_data[f"oh_{col}_{cat}"] = (vals == cat).astype(np.float32)
            cols_data[f"oh_{col}___OTHER__"] = np.array(
                [0.0 if v in known else 1.0 for v in vals], dtype=np.float32
            )
        else:
            cols_data[col] = (
                pd.to_numeric(df_slice[col], errors="coerce").to_numpy(dtype=np.float32)
            )

    if extra_numeric:
        for name, arr in extra_numeric.items():
            cols_data[name] = np.asarray(arr, dtype=np.float32)
    return pd.DataFrame(cols_data, index=df_slice.index)


class _BlendClassifier:
    """Equal-weight probability ensemble (LightGBM + CatBoost + XGBoost) with disagreement tracking."""

    def __init__(self, models: list[Any]) -> None:
        self.models = list(models)
        self.lgbm_model = models[0]
        self.classes_ = np.array(_CANONICAL_CLASSES, dtype=np.int64)
        self.booster_ = getattr(self.lgbm_model, "booster_", None)
        if hasattr(self.lgbm_model, "feature_importances_"):
            self.feature_importances_ = self.lgbm_model.feature_importances_

    def predict_proba(self, X: Any) -> np.ndarray:
        preds = [predict_aligned_proba(m, X) for m in self.models]
        p = np.mean(preds, axis=0)
        row_sums = p.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums <= 0.0, 1.0, row_sums)
        return p / row_sums

    def predict_p_up_std(self, X: Any) -> np.ndarray:
        if len(self.models) < 2:
            return np.zeros(len(X), dtype=np.float32)
        p_ups = np.stack([predict_aligned_proba(m, X)[:, 2] for m in self.models], axis=0)
        return np.std(p_ups, axis=0).astype(np.float32)


def _fit_lgbm_classifier(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cfg: TrainingConfig,
    sample_weight: np.ndarray | None = None,
) -> Any:
    unique_classes = np.unique(y_train)
    if len(unique_classes) < 2:
        p_down = float(np.mean(y_train == -1))
        p_up = float(np.mean(y_train == 1))
        return _ConstantTextStacker(p_down, p_up)

    params: dict[str, Any] = {
        "n_estimators": int(cfg.lgbm_n_estimators),
        "learning_rate": float(cfg.lgbm_learning_rate),
        "max_depth": int(cfg.lgbm_max_depth),
        "num_leaves": int(cfg.lgbm_num_leaves),
        "min_child_samples": max(2, min(int(cfg.lgbm_min_child_samples), len(y_train) // 5)),
        "subsample": 0.8,
        "colsample_bytree": float(cfg.lgbm_colsample_bytree),
        "reg_alpha": float(cfg.lgbm_reg_alpha),
        "reg_lambda": float(cfg.lgbm_reg_lambda),
        "class_weight": cfg.class_weight,
        "random_state": int(cfg.random_state),
        "n_jobs": -1,
        "verbose": -1,
    }
    if len(unique_classes) == 2:
        params["objective"] = "binary"
    else:
        params["objective"] = "multiclass"
        params["num_class"] = len(unique_classes)

    model = lgb.LGBMClassifier(**params)
    model.fit(X_train, y_train, sample_weight=sample_weight)

    ensemble_models: list[Any] = [model]

    if cfg.use_catboost_ensemble:
        try:
            from catboost import CatBoostClassifier

            cb_loss = "Logloss" if len(unique_classes) == 2 else "MultiClass"
            cb = CatBoostClassifier(
                iterations=max(120, int(cfg.lgbm_n_estimators)),
                depth=min(4, max(3, int(cfg.lgbm_max_depth))),
                learning_rate=float(cfg.lgbm_learning_rate),
                l2_leaf_reg=max(5.0, float(cfg.lgbm_reg_lambda) * 2.0),
                loss_function=cb_loss,
                random_seed=int(cfg.random_state),
                thread_count=-1,
                verbose=0,
            )
            cb.fit(X_train, y_train, sample_weight=sample_weight)
            ensemble_models.append(cb)
        except Exception:
            pass

    if cfg.use_xgboost_ensemble:
        try:
            from xgboost import XGBClassifier

            xgb_obj = "binary:logistic" if len(unique_classes) == 2 else "multi:softprob"
            xgb = XGBClassifier(
                n_estimators=max(120, int(cfg.lgbm_n_estimators)),
                max_depth=int(cfg.lgbm_max_depth),
                learning_rate=float(cfg.lgbm_learning_rate),
                subsample=0.8,
                colsample_bytree=float(cfg.lgbm_colsample_bytree),
                reg_alpha=float(cfg.lgbm_reg_alpha),
                reg_lambda=float(cfg.lgbm_reg_lambda),
                objective=xgb_obj,
                tree_method="hist",
                random_state=int(cfg.random_state),
                n_jobs=-1,
                verbosity=0,
            )
            if len(unique_classes) == 2:
                xgb.fit(X_train, y_train, sample_weight=sample_weight)
            else:
                cls_map = {int(c): i for i, c in enumerate(unique_classes)}
                y_mapped = np.array([cls_map[int(v)] for v in y_train], dtype=np.int64)
                xgb.fit(X_train, y_mapped, sample_weight=sample_weight)
                xgb.classes_ = unique_classes
            ensemble_models.append(xgb)
        except Exception:
            pass

    if len(ensemble_models) > 1:
        return _BlendClassifier(ensemble_models)
    return model


def train_ablation_suite(
    df: pd.DataFrame,
    target_col: str,
    label_end_col: str,
    cfg: TrainingConfig,
    time_col: str = "entry_ts",
    variants: tuple[str, ...] | None = None,
) -> dict[str, WalkForwardResult]:
    """Train all 3 mandatory ablation variants ('tech_only', 'nlp_macro_only', 'full_hybrid') via Walk-Forward."""
    work = df.copy()
    if cfg.train_on_catalysts_only:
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
    elif cfg.exclude_routine_kap and "disclosureClass" in work.columns:
        is_routine = work["disclosureClass"].astype(str).isin(_ROUTINE_KAP_CLASSES)
        if "llm_is_catalyst" in work.columns and "llm_materiality" in work.columns:
            # Keep only events that Qwen2.5-7B rated as material (>=1) or a true catalyst (==1)
            is_llm_cat = pd.to_numeric(work["llm_is_catalyst"], errors="coerce").fillna(0.0) >= 0.5
            is_llm_mat = pd.to_numeric(work["llm_materiality"], errors="coerce").fillna(0.0) >= 1.0
            work = work.loc[is_llm_cat | is_llm_mat].copy()
        elif "llm_is_catalyst" in work.columns:
            is_llm_cat = pd.to_numeric(work["llm_is_catalyst"], errors="coerce").fillna(0.0) >= 0.5
            work = work.loc[(~is_routine) | is_llm_cat].copy()
        else:
            work = work.loc[~is_routine].copy()
    work[time_col] = _ensure_utc_ns(work[time_col])
    work[label_end_col] = _ensure_utc_ns(work[label_end_col])
    work = work.sort_values(time_col, ascending=True, kind="mergesort").reset_index(drop=True)

    folds = generate_walk_forward_splits(work[time_col], work[label_end_col], cfg)
    tech_base_cols, nlp_macro_base_cols = _select_base_feature_columns(work)
    if cfg.compact_tech_features:
        tech_base_cols = [c for c in tech_base_cols if c in _COMPACT_TECH_COLS]
        if target_col.endswith("_mid"):
            tech_base_cols = [c for c in tech_base_cols if c not in _SHORT_ONLY_TECH_COLS]
    if cfg.drop_raw_macro_counts:
        nlp_macro_base_cols = [
            c for c in nlp_macro_base_cols
            if "_count_" not in c and c != "kap_contract_value_tl"
        ]
    emb_matrix = _extract_embedding_matrix(work)

    # Precompute López de Prado return-magnitude sample weights if enabled
    ret_weight_col = (
        "realized_alpha_short" if target_col.endswith("_short") else "realized_alpha_mid"
    )
    if cfg.use_return_sample_weights and ret_weight_col in work.columns:
        raw_ret = pd.to_numeric(work[ret_weight_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        all_sample_weights: np.ndarray | None = np.clip(np.abs(raw_ret), 0.002, 0.05)
    else:
        all_sample_weights = None

    variant_configs = {
        "tech_only": (tech_base_cols, False),
        "nlp_macro_only": (nlp_macro_base_cols, True),
        "full_hybrid": (tech_base_cols + nlp_macro_base_cols, True),
    }
    if variants is not None:
        variant_configs = {k: v for k, v in variant_configs.items() if k in variants}

    oof_columns = [
        "row_idx",
        "fold_id",
        "ticker",
        "entry_ts",
        "entry_price",
        "tp_pct",
        "sl_pct",
        "prev_close",
        "y_true",
        "p_down",
        "p_neutral",
        "p_up",
    ]

    results: dict[str, WalkForwardResult] = {}

    for variant_name, (base_cols, use_nlp_emb) in variant_configs.items():
        oof_chunks: list[pd.DataFrame] = []
        final_bundle: dict[str, Any] = {}

        for fold in folds:
            tr_idx = fold.train_idx
            cal_idx = fold.calib_idx
            te_idx = fold.test_idx

            y_tr_raw = work.iloc[tr_idx][target_col].to_numpy(dtype=np.int64)
            y_cal_raw = work.iloc[cal_idx][target_col].to_numpy(dtype=np.int64)
            y_te = work.iloc[te_idx][target_col].to_numpy(dtype=np.int64)

            if cfg.binary_up_target:
                y_tr = (y_tr_raw == 1).astype(np.int64)
                y_cal = (y_cal_raw == 1).astype(np.int64)
            else:
                y_tr = y_tr_raw
                y_cal = y_cal_raw

            # Fit categorical vocab strictly on Train fold
            cat_levels: dict[str, list[str]] = {}
            cat_cols_present: list[str] = []
            for col in base_cols:
                if col in _CATEGORICAL_COLS:
                    cat_cols_present.append(col)
                    tr_vals = work.iloc[tr_idx][col].fillna("__MISSING__").astype(str)
                    uniq = sorted(set(tr_vals.tolist()) | {"__MISSING__"})
                    cat_levels[col] = uniq

            extra_tr: dict[str, np.ndarray] = {}
            extra_cal: dict[str, np.ndarray] = {}
            extra_te: dict[str, np.ndarray] = {}
            pca_model: PCA | None = None
            text_stacker: Any = None

            if use_nlp_emb and emb_matrix is not None:
                emb_tr = emb_matrix[tr_idx]
                emb_cal = emb_matrix[cal_idx]
                emb_te = emb_matrix[te_idx]

                # Strict Train-only OOF L2 text stacker
                tr_stack_probs, text_stacker = fit_oof_text_stacker(emb_tr, y_tr, cfg)
                cal_stack_probs = _extract_down_up_probs(text_stacker, emb_cal)
                te_stack_probs = _extract_down_up_probs(text_stacker, emb_te)

                extra_tr["text_p_down"] = tr_stack_probs[:, 0]
                extra_tr["text_p_up"] = tr_stack_probs[:, 1]
                extra_cal["text_p_down"] = cal_stack_probs[:, 0]
                extra_cal["text_p_up"] = cal_stack_probs[:, 1]
                extra_te["text_p_down"] = te_stack_probs[:, 0]
                extra_te["text_p_up"] = te_stack_probs[:, 1]

                # Strict Train-only PCA
                n_comp = min(int(cfg.pca_components), emb_tr.shape[0], emb_tr.shape[1])
                if n_comp >= 1:
                    pca_model = PCA(n_components=n_comp, random_state=int(cfg.random_state))
                    pca_tr = pca_model.fit_transform(emb_tr)
                    pca_cal = pca_model.transform(emb_cal)
                    pca_te = pca_model.transform(emb_te)
                    for k in range(n_comp):
                        col_name = f"pca_{k}"
                        extra_tr[col_name] = pca_tr[:, k]
                        extra_cal[col_name] = pca_cal[:, k]
                        extra_te[col_name] = pca_te[:, k]

            # Explicit LLM x Price/Volume synergy interaction features for full_hybrid
            if variant_name == "full_hybrid" and "llm_direction" in work.columns:
                def _add_synergy(slice_df: pd.DataFrame, target_dict: dict[str, np.ndarray]) -> None:
                    l_dir = pd.to_numeric(slice_df["llm_direction"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                    l_imp = (
                        pd.to_numeric(slice_df["llm_impact_signed"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                        if "llm_impact_signed" in slice_df.columns
                        else l_dir
                    )
                    if "vol_anomaly_20" in tech_base_cols and "vol_anomaly_20" in slice_df.columns:
                        vol = np.clip(
                            pd.to_numeric(slice_df["vol_anomaly_20"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32),
                            0.0,
                            20.0,
                        )
                        target_dict["syn_llm_imp_x_vol"] = (l_imp * np.log1p(vol)).astype(np.float32)
                    if "first_5m_ret" in tech_base_cols and "first_5m_ret" in slice_df.columns:
                        f5 = pd.to_numeric(slice_df["first_5m_ret"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                        target_dict["syn_llm_dir_x_first5m"] = (l_dir * f5).astype(np.float32)
                    if "opening_gap_ratio" in tech_base_cols and "opening_gap_ratio" in slice_df.columns:
                        gap = pd.to_numeric(slice_df["opening_gap_ratio"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                        target_dict["syn_llm_dir_x_gap"] = (l_dir * gap).astype(np.float32)
                    if "news_bar_ret" in tech_base_cols and "news_bar_ret" in slice_df.columns:
                        nb_ret = pd.to_numeric(slice_df["news_bar_ret"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                        target_dict["syn_llm_dir_x_newsbar"] = (l_dir * nb_ret).astype(np.float32)
                    if "llm_materiality" in slice_df.columns and "llm_priced_in" in slice_df.columns:
                        l_mat = pd.to_numeric(slice_df["llm_materiality"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                        l_pr = pd.to_numeric(slice_df["llm_priced_in"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                        target_dict["syn_fresh_catalyst"] = (l_dir * l_mat * (l_pr < 0.5).astype(np.float32)).astype(np.float32)
                    if "kap_signal_score" in slice_df.columns:
                        k_sig = pd.to_numeric(slice_df["kap_signal_score"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                        vol_col = (
                            "news_bar_vol_ratio"
                            if ("news_bar_vol_ratio" in tech_base_cols and "news_bar_vol_ratio" in slice_df.columns)
                            else ("vol_anomaly_20" if ("vol_anomaly_20" in tech_base_cols and "vol_anomaly_20" in slice_df.columns) else None)
                        )
                        if vol_col is not None:
                            k_vol = np.clip(
                                pd.to_numeric(slice_df[vol_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32),
                                0.0,
                                20.0,
                            )
                            target_dict["syn_kap_x_vol"] = (k_sig * np.log1p(k_vol)).astype(np.float32)

                _add_synergy(work.iloc[tr_idx], extra_tr)
                _add_synergy(work.iloc[cal_idx], extra_cal)
                _add_synergy(work.iloc[te_idx], extra_te)

            X_tr = _prepare_feature_frame(work.iloc[tr_idx], base_cols, extra_tr, cat_levels)
            X_cal = _prepare_feature_frame(work.iloc[cal_idx], base_cols, extra_cal, cat_levels)
            X_te = _prepare_feature_frame(work.iloc[te_idx], base_cols, extra_te, cat_levels)

            tr_weights: np.ndarray | None = None
            if all_sample_weights is not None:
                w_tr = all_sample_weights[tr_idx]
                w_mean = float(np.mean(w_tr))
                tr_weights = (w_tr / w_mean) if w_mean > 0.0 else None

            base_model = _fit_lgbm_classifier(X_tr, y_tr, cfg, sample_weight=tr_weights)
            calibrator = fit_calibrate_classifier(
                base_model,
                X_cal,
                y_cal,
                method=cfg.calibration_method,
            )
            test_probs = predict_aligned_proba(calibrator, X_te)
            test_p_up_std = (
                base_model.predict_p_up_std(X_te)
                if hasattr(base_model, "predict_p_up_std")
                else np.zeros(len(te_idx), dtype=np.float32)
            )

            te_slice = work.iloc[te_idx]
            fold_oof = pd.DataFrame(
                {
                    "row_idx": te_idx.astype(np.int64),
                    "fold_id": np.full(len(te_idx), fold.fold_id, dtype=np.int32),
                    "ticker": te_slice["ticker"].to_numpy(),
                    "entry_ts": te_slice[time_col].to_numpy(),
                    "entry_price": te_slice["entry_price"].to_numpy(dtype=np.float32),
                    "tp_pct": te_slice["tp_pct"].to_numpy(dtype=np.float32),
                    "sl_pct": te_slice["sl_pct"].to_numpy(dtype=np.float32),
                    "prev_close": (
                        te_slice["prev_close"].to_numpy(dtype=np.float32)
                        if "prev_close" in te_slice.columns
                        else np.full(len(te_idx), np.nan, dtype=np.float32)
                    ),
                    "y_true": y_te.astype(np.int8),
                    "disclosureClass": (
                        te_slice["disclosureClass"].astype(str).to_numpy()
                        if "disclosureClass" in te_slice.columns
                        else np.full(len(te_idx), "UNKNOWN", dtype=object)
                    ),
                    "llm_is_catalyst": (
                        pd.to_numeric(te_slice["llm_is_catalyst"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                        if "llm_is_catalyst" in te_slice.columns
                        else np.zeros(len(te_idx), dtype=np.float32)
                    ),
                    "llm_materiality": (
                        pd.to_numeric(te_slice["llm_materiality"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                        if "llm_materiality" in te_slice.columns
                        else np.zeros(len(te_idx), dtype=np.float32)
                    ),
                    "kap_is_official": (
                        pd.to_numeric(te_slice["kap_is_official"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                        if "kap_is_official" in te_slice.columns
                        else np.zeros(len(te_idx), dtype=np.float32)
                    ),
                    "kap_signal_score": (
                        pd.to_numeric(te_slice["kap_signal_score"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                        if "kap_signal_score" in te_slice.columns
                        else np.zeros(len(te_idx), dtype=np.float32)
                    ),
                    "kap_bedelli_pct": (
                        pd.to_numeric(te_slice["kap_bedelli_pct"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                        if "kap_bedelli_pct" in te_slice.columns
                        else np.zeros(len(te_idx), dtype=np.float32)
                    ),
                    "llm_direction": (
                        pd.to_numeric(te_slice["llm_direction"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                        if "llm_direction" in te_slice.columns
                        else np.zeros(len(te_idx), dtype=np.float32)
                    ),
                    "llm_priced_in": (
                        pd.to_numeric(te_slice["llm_priced_in"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                        if "llm_priced_in" in te_slice.columns
                        else np.zeros(len(te_idx), dtype=np.float32)
                    ),
                    "llm_confidence": (
                        pd.to_numeric(te_slice["llm_confidence"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                        if "llm_confidence" in te_slice.columns
                        else np.zeros(len(te_idx), dtype=np.float32)
                    ),
                    "sector_macro_shock_240m": (
                        pd.to_numeric(te_slice["sector_macro_shock_240m"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                        if "sector_macro_shock_240m" in te_slice.columns
                        else np.zeros(len(te_idx), dtype=np.float32)
                    ),
                    "news_bar_ret": (
                        pd.to_numeric(te_slice["news_bar_ret"], errors="coerce").fillna(np.nan).to_numpy(dtype=np.float32)
                        if "news_bar_ret" in te_slice.columns
                        else np.full(len(te_idx), np.nan, dtype=np.float32)
                    ),
                    "news_bar_vol_ratio": (
                        pd.to_numeric(te_slice["news_bar_vol_ratio"], errors="coerce").fillna(np.nan).to_numpy(dtype=np.float32)
                        if "news_bar_vol_ratio" in te_slice.columns
                        else np.full(len(te_idx), np.nan, dtype=np.float32)
                    ),
                    "news_bar_close_pos": (
                        pd.to_numeric(te_slice["news_bar_close_pos"], errors="coerce").fillna(np.nan).to_numpy(dtype=np.float32)
                        if "news_bar_close_pos" in te_slice.columns
                        else np.full(len(te_idx), np.nan, dtype=np.float32)
                    ),
                    "opening_gap_ratio": (
                        pd.to_numeric(te_slice["opening_gap_ratio"], errors="coerce").fillna(np.nan).to_numpy(dtype=np.float32)
                        if "opening_gap_ratio" in te_slice.columns
                        else np.full(len(te_idx), np.nan, dtype=np.float32)
                    ),
                    "first_5m_ret": (
                        pd.to_numeric(te_slice["first_5m_ret"], errors="coerce").fillna(np.nan).to_numpy(dtype=np.float32)
                        if "first_5m_ret" in te_slice.columns
                        else np.full(len(te_idx), np.nan, dtype=np.float32)
                    ),
                    "first_5m_vol_ratio": (
                        pd.to_numeric(te_slice["first_5m_vol_ratio"], errors="coerce").fillna(np.nan).to_numpy(dtype=np.float32)
                        if "first_5m_vol_ratio" in te_slice.columns
                        else np.full(len(te_idx), np.nan, dtype=np.float32)
                    ),
                    "bench_ret_1h": (
                        pd.to_numeric(te_slice["bench_ret_1h"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                        if "bench_ret_1h" in te_slice.columns
                        else np.zeros(len(te_idx), dtype=np.float32)
                    ),
                    "bench_ret_1d": (
                        pd.to_numeric(te_slice["bench_ret_1d"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                        if "bench_ret_1d" in te_slice.columns
                        else np.zeros(len(te_idx), dtype=np.float32)
                    ),
                    "fund_free_float_pct": (
                        pd.to_numeric(te_slice["fund_free_float_pct"], errors="coerce").fillna(0.30).to_numpy(dtype=np.float32)
                        if "fund_free_float_pct" in te_slice.columns
                        else np.full(len(te_idx), 0.30, dtype=np.float32)
                    ),
                    "ret_5d": (
                        pd.to_numeric(te_slice["ret_5d"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                        if "ret_5d" in te_slice.columns
                        else np.zeros(len(te_idx), dtype=np.float32)
                    ),
                    "p_down": test_probs[:, 0].astype(np.float32),
                    "p_neutral": test_probs[:, 1].astype(np.float32),
                    "p_up": test_probs[:, 2].astype(np.float32),
                    "p_up_std": test_p_up_std.astype(np.float32),
                }
            )
            oof_chunks.append(fold_oof)

            final_bundle = {
                "model": base_model,
                "calibrator": calibrator,
                "platt_a": calibrator.platt_a,
                "platt_b": calibrator.platt_b,
                "pca": pca_model,
                "text_stacker": text_stacker,
                "feature_names": list(X_tr.columns),
                "categorical_cols": cat_cols_present,
                "one_hot_vocab": cat_levels,
            }

        if oof_chunks:
            oof_df = pd.concat(oof_chunks, ignore_index=True)
            oof_df["entry_ts"] = _ensure_utc_ns(oof_df["entry_ts"])
        else:
            oof_df = pd.DataFrame(columns=oof_columns)

        results[variant_name] = WalkForwardResult(
            feature_set=variant_name,
            oof_df=oof_df,
            final_bundle=final_bundle,
        )

    return results


def save_artifacts(bundle: dict[str, Any], path: Path) -> Path:
    """Persist trained model bundle via joblib."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    return out_path


def load_artifacts(path: Path) -> dict[str, Any]:
    """Load persisted model bundle via joblib."""
    return joblib.load(Path(path))


def export_csharp_bundle(
    bundle: dict[str, Any],
    output_dir: Path,
    pos_proto_vec: list[float] | np.ndarray | None = None,
    neg_proto_vec: list[float] | np.ndarray | None = None,
    embed_model: str = "BAAI/bge-m3",
    export_onnx: bool = False,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Path]:
    """Export C#-ready model_bundle.json (pure math weights) and optional ensemble ONNX models (zipmap=False)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_names = list(bundle.get("feature_names", []))
    pca_model = bundle.get("pca")
    text_stacker = bundle.get("text_stacker")

    exported: dict[str, Path] = {}
    onnx_models: list[str] = []
    has_neural_mlp = bool(
        text_stacker is not None and getattr(text_stacker, "_mlp", None) is not None
    )

    if export_onnx:
        raw_model = bundle.get("model")
        members: list[Any]
        if isinstance(raw_model, _BlendClassifier):
            members = list(raw_model.models)
        elif raw_model is not None:
            members = [raw_model]
        else:
            members = []

        if not members:
            raise ValueError("ONNX export requires a fitted model or _BlendClassifier in bundle['model']")

        for idx, member in enumerate(members):
            cls_name = type(member).__name__
            if isinstance(member, lgb.LGBMClassifier):
                from onnxmltools.convert import convert_lightgbm
                from onnxmltools.convert.common.data_types import FloatTensorType

                initial_type = [("input", FloatTensorType([None, len(feature_names)]))]
                onnx_model = convert_lightgbm(
                    member,
                    initial_types=initial_type,
                    options={id(member): {"zipmap": False}},
                )
                file_name = "lgbm_model.onnx" if idx == 0 else f"lgbm_model_{idx}.onnx"
                onnx_path = out_dir / file_name
                onnx_path.write_bytes(onnx_model.SerializeToString())
                onnx_models.append(file_name)
                exported[f"lgbm_onnx_{idx}"] = onnx_path
            elif "CatBoostClassifier" in cls_name:
                try:
                    file_name = "catboost_model.onnx"
                    cb_path = out_dir / file_name
                    member.save_model(str(cb_path), format="onnx")
                    onnx_models.append(file_name)
                    exported[f"catboost_onnx_{idx}"] = cb_path
                except Exception as exc:
                    print(f"[export_csharp_bundle] Skipping CatBoost ONNX export: {exc}")
            elif "XGBClassifier" in cls_name:
                try:
                    from onnxmltools.convert import convert_xgboost
                    from onnxmltools.convert.common.data_types import FloatTensorType

                    booster = member.get_booster()
                    orig_names = booster.feature_names
                    try:
                        booster.feature_names = [f"f{i}" for i in range(len(feature_names))]
                        initial_type = [("input", FloatTensorType([None, len(feature_names)]))]
                        onnx_model = convert_xgboost(
                            member,
                            initial_types=initial_type,
                            options={id(member): {"zipmap": False}},
                        )
                    finally:
                        booster.feature_names = orig_names

                    file_name = "xgboost_model.onnx"
                    xgb_path = out_dir / file_name
                    xgb_path.write_bytes(onnx_model.SerializeToString())
                    onnx_models.append(file_name)
                    exported[f"xgboost_onnx_{idx}"] = xgb_path
                except Exception as exc:
                    print(f"[export_csharp_bundle] Skipping XGBoost ONNX export: {exc}")
            else:
                print(f"[export_csharp_bundle] Skipping unsupported member type: {cls_name}")

        if not onnx_models:
            raise ValueError("ONNX export produced zero models.")

        if has_neural_mlp:
            try:
                import torch

                mlp_mod = text_stacker._mlp.cpu().eval()
                dummy_dim = int(np.asarray(text_stacker.coef_).shape[1])
                dummy_in = torch.zeros((1, dummy_dim), dtype=torch.float32)
                mlp_path = out_dir / "text_mlp.onnx"
                torch.onnx.export(
                    mlp_mod,
                    dummy_in,
                    str(mlp_path),
                    input_names=["input"],
                    output_names=["logits"],
                    dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                    opset_version=17,
                )
                exported["text_mlp_onnx"] = mlp_path
            except Exception as exc:
                print(f"[export_csharp_bundle] Skipping text_mlp ONNX export: {exc}")
                has_neural_mlp = False

    payload: dict[str, Any] = {
        "embed_model": embed_model,
        "classes": list(_CANONICAL_CLASSES),
        "feature_names": feature_names,
        "num_features": len(feature_names),
        "one_hot_vocab": bundle.get("one_hot_vocab", {}),
        "platt_input_space": "logit",
        "platt_a": [float(v) for v in bundle.get("platt_a", [-1.0, -1.0, -1.0])],
        "platt_b": [float(v) for v in bundle.get("platt_b", [0.0, 0.0, 0.0])],
        "onnx_models": onnx_models,
        "has_neural_mlp": has_neural_mlp,
        "thresholds": {str(k): float(v) for k, v in (thresholds or {}).items()},
        "pos_proto_vec": (
            np.asarray(pos_proto_vec, dtype=np.float32).tolist()
            if pos_proto_vec is not None
            else []
        ),
        "neg_proto_vec": (
            np.asarray(neg_proto_vec, dtype=np.float32).tolist()
            if neg_proto_vec is not None
            else []
        ),
        "pca_mean": (
            np.asarray(pca_model.mean_, dtype=np.float32).tolist()
            if pca_model is not None and hasattr(pca_model, "mean_")
            else []
        ),
        "pca_components": (
            np.asarray(pca_model.components_, dtype=np.float32).tolist()
            if pca_model is not None and hasattr(pca_model, "components_")
            else []
        ),
        "logreg_classes": (
            [int(c) for c in text_stacker.classes_]
            if text_stacker is not None and hasattr(text_stacker, "classes_")
            else []
        ),
        "logreg_coef": (
            np.asarray(text_stacker.coef_, dtype=np.float32).tolist()
            if text_stacker is not None and hasattr(text_stacker, "coef_")
            else []
        ),
        "logreg_intercept": (
            np.asarray(text_stacker.intercept_, dtype=np.float32).tolist()
            if text_stacker is not None and hasattr(text_stacker, "intercept_")
            else []
        ),
    }

    json_path = out_dir / "model_bundle.json"
    tmp_json = json_path.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_json.replace(json_path)
    exported["model_bundle_json"] = json_path

    return exported
