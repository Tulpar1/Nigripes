"""3-way purged & embargoed walk-forward training, OOF L2 text stacking, and probability calibration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit

from pipeline.config_loader import TrainingConfig

try:
    from sklearn.frozen import FrozenEstimator  # scikit-learn >= 1.6

    _HAS_FROZEN_ESTIMATOR = True
except ImportError:  # pragma: no cover - fallback for sklearn < 1.6
    FrozenEstimator = None  # type: ignore[assignment]
    _HAS_FROZEN_ESTIMATOR = False

_CANONICAL_CLASSES = (-1, 0, 1)
_CATEGORICAL_COLS = ("source", "disclosureClass")

_TECH_PREFIXES = (
    "ret_",
    "vol_anomaly_",
    "rel_strength_",
    "first_5m_",
)
_TECH_EXACT = {
    "atr_14",
    "atr_pct",
    "opening_gap_ratio",
}

_NLP_MACRO_PREFIXES = (
    "zs_fin_",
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


def fit_calibrate_classifier(
    base_model: Any,
    X_calib: Any,
    y_calib: np.ndarray,
    method: str = "sigmoid",
) -> Any:
    """Calibrate a pre-fitted classifier using FrozenEstimator (sklearn >= 1.6) or cv='prefit' fallback."""
    y_arr = np.asarray(y_calib, dtype=np.int64)
    unique_calib, counts = np.unique(y_arr, return_counts=True)
    if len(unique_calib) < 2 or len(y_arr) < 2:
        return base_model

    base_classes = set(int(c) for c in getattr(base_model, "classes_", ()))
    calib_classes = set(int(c) for c in unique_calib)

    # If calibration slice is missing one of the base_model's classes, CalibratedClassifierCV
    # with FrozenEstimator/prefit can raise or drop a class; calibrate when class sets match,
    # otherwise fall back cleanly to the already-fitted base_model (whose probabilities sum to 1.0).
    if base_classes and calib_classes != base_classes:
        return base_model

    min_count = int(counts.min())
    if _HAS_FROZEN_ESTIMATOR and min_count < 2:
        return base_model

    try:
        if _HAS_FROZEN_ESTIMATOR:
            calibrator = CalibratedClassifierCV(
                FrozenEstimator(base_model),
                method=method,
                cv=min(5, min_count),
            )
        else:  # pragma: no cover
            calibrator = CalibratedClassifierCV(
                base_model,
                cv="prefit",
                method=method,
            )
        calibrator.fit(X_calib, y_arr)
        return calibrator
    except ValueError:
        return base_model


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
            clf = LogisticRegression(
                C=float(cfg.logreg_c),
                max_iter=500,
                random_state=int(cfg.random_state),
            )
            clf.fit(X_arr[tr_idx], y_tr)
            oof_feats[val_idx] = _extract_down_up_probs(clf, X_arr[val_idx])

    full_clf = LogisticRegression(
        C=float(cfg.logreg_c),
        max_iter=500,
        random_state=int(cfg.random_state),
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
    category_levels: dict[str, list[str]],
) -> pd.DataFrame:
    out = pd.DataFrame(index=df_slice.index)
    for col in base_cols:
        if col in _CATEGORICAL_COLS:
            vals = df_slice[col].fillna("__MISSING__").astype(str)
            cats = category_levels[col]
            out[col] = pd.Categorical(vals, categories=cats)
        else:
            out[col] = pd.to_numeric(df_slice[col], errors="coerce").astype(np.float32)

    if extra_numeric:
        for name, arr in extra_numeric.items():
            out[name] = np.asarray(arr, dtype=np.float32)
    return out


def _fit_lgbm_classifier(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cfg: TrainingConfig,
) -> Any:
    unique_classes = np.unique(y_train)
    if len(unique_classes) < 2:
        p_down = float(np.mean(y_train == -1))
        p_up = float(np.mean(y_train == 1))
        return _ConstantTextStacker(p_down, p_up)

    params: dict[str, Any] = {
        "n_estimators": 80,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_child_samples": max(2, min(20, len(y_train) // 5)),
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "class_weight": cfg.class_weight,
        "random_state": int(cfg.random_state),
        "n_jobs": 1,
        "verbose": -1,
    }
    if len(unique_classes) == 2:
        params["objective"] = "binary"
    else:
        params["objective"] = "multiclass"
        params["num_class"] = len(unique_classes)

    model = lgb.LGBMClassifier(**params)
    model.fit(X_train, y_train)
    return model


def train_ablation_suite(
    df: pd.DataFrame,
    target_col: str,
    label_end_col: str,
    cfg: TrainingConfig,
    time_col: str = "entry_ts",
) -> dict[str, WalkForwardResult]:
    """Train all 3 mandatory ablation variants ('tech_only', 'nlp_macro_only', 'full_hybrid') via Walk-Forward."""
    work = df.copy()
    work[time_col] = _ensure_utc_ns(work[time_col])
    work[label_end_col] = _ensure_utc_ns(work[label_end_col])
    work = work.sort_values(time_col, ascending=True, kind="mergesort").reset_index(drop=True)

    folds = generate_walk_forward_splits(work[time_col], work[label_end_col], cfg)
    tech_base_cols, nlp_macro_base_cols = _select_base_feature_columns(work)
    emb_matrix = _extract_embedding_matrix(work)

    variant_configs = {
        "tech_only": (tech_base_cols, False),
        "nlp_macro_only": (nlp_macro_base_cols, True),
        "full_hybrid": (tech_base_cols + nlp_macro_base_cols, True),
    }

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

            y_tr = work.iloc[tr_idx][target_col].to_numpy(dtype=np.int64)
            y_cal = work.iloc[cal_idx][target_col].to_numpy(dtype=np.int64)
            y_te = work.iloc[te_idx][target_col].to_numpy(dtype=np.int64)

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

            X_tr = _prepare_feature_frame(work.iloc[tr_idx], base_cols, extra_tr, cat_levels)
            X_cal = _prepare_feature_frame(work.iloc[cal_idx], base_cols, extra_cal, cat_levels)
            X_te = _prepare_feature_frame(work.iloc[te_idx], base_cols, extra_te, cat_levels)

            base_model = _fit_lgbm_classifier(X_tr, y_tr, cfg)
            calibrator = fit_calibrate_classifier(
                base_model,
                X_cal,
                y_cal,
                method=cfg.calibration_method,
            )
            test_probs = predict_aligned_proba(calibrator, X_te)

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
                    "p_down": test_probs[:, 0].astype(np.float32),
                    "p_neutral": test_probs[:, 1].astype(np.float32),
                    "p_up": test_probs[:, 2].astype(np.float32),
                }
            )
            oof_chunks.append(fold_oof)

            final_bundle = {
                "model": base_model,
                "calibrator": calibrator,
                "pca": pca_model,
                "text_stacker": text_stacker,
                "feature_names": list(X_tr.columns),
                "categorical_cols": cat_cols_present,
                "category_levels": cat_levels,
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
