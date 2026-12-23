"""Knowledge Distillation Loss Audit: Qwen-14B Teacher vs Local Zero-LLM ONNX Student vs No-LLM.

Strictly causal (zero look-ahead): for each chronological Walk-Forward fold, the 6 lightweight
student models (Ridge / LogisticRegression on 1024-d BGE-M3 + deterministic KAP + source/class)
are fitted ONLY on news strictly prior to `fold.train_end_ts`, and evaluated end-to-end through
the exact same `04_train_wf` + `05_backtest` pipeline (including SC-5 & Hard Veto stress tests).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

from pipeline.config_loader import BacktestConfig, TrainingConfig

LLM_RAW_TARGETS: tuple[tuple[str, str, float, float], ...] = (
    ("llm_direction", "reg", -2.0, 2.0),
    ("llm_surprise", "reg", 0.0, 3.0),
    ("llm_materiality", "reg", 0.0, 3.0),
    ("llm_is_catalyst", "clf", 0.0, 1.0),
    ("llm_priced_in", "reg", 0.0, 2.0),
    ("llm_confidence", "reg", 0.0, 3.0),
)
LLM_ALL_COLS = tuple(t[0] for t in LLM_RAW_TARGETS) + ("llm_impact_signed",)

_KAP_STUDENT_COLS = (
    "kap_is_official",
    "kap_signal_score",
    "kap_event_strength",
    "kap_bedelsiz_pct",
    "kap_bedelli_pct",
    "kap_has_spk_approved",
    "kap_has_spk_applied",
    "kap_has_new_contract",
    "kap_contract_rev_pct",
    "kap_has_dividend",
    "kap_has_buyback",
    "zs_fin_pos",
    "zs_fin_neg",
    "zs_fin_diff",
)


def _extract_emb_matrix(df: pd.DataFrame) -> np.ndarray:
    """Extract (N, D) float32 embedding matrix from `emb_vec` column."""
    if "emb_vec" not in df.columns or len(df) == 0:
        return np.zeros((len(df), 0), dtype=np.float32)
    sample = next((v for v in df["emb_vec"] if v is not None), None)
    if sample is None:
        return np.zeros((len(df), 0), dtype=np.float32)
    dim = len(sample)
    out = np.zeros((len(df), dim), dtype=np.float32)
    for i, v in enumerate(df["emb_vec"]):
        if v is not None and len(v) == dim:
            out[i] = np.asarray(v, dtype=np.float32)
    return out


class _TabularMetaEncoder:
    """Fit-on-train scaler + one-hot encoder for deterministic KAP/source/disclosureClass."""

    def __init__(self) -> None:
        self.num_cols: list[str] = []
        self.src_cats: list[str] = []
        self.disc_cats: list[str] = []
        self.scaler = StandardScaler()

    def fit(self, df: pd.DataFrame) -> "_TabularMetaEncoder":
        self.num_cols = [c for c in _KAP_STUDENT_COLS if c in df.columns]
        if self.num_cols:
            num = df[self.num_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            self.scaler.fit(num)
        if "source" in df.columns:
            vc = df["source"].astype(str).value_counts()
            self.src_cats = vc[vc >= 20].index.tolist()[:25]
        if "disclosureClass" in df.columns:
            vc = df["disclosureClass"].astype(str).value_counts()
            self.disc_cats = vc[vc >= 20].index.tolist()[:25]
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        parts: list[np.ndarray] = []
        if self.num_cols:
            num = df[self.num_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            parts.append(self.scaler.transform(num).astype(np.float32))
        if self.src_cats and "source" in df.columns:
            s = df["source"].astype(str).to_numpy()
            oh = np.column_stack([(s == c).astype(np.float32) for c in self.src_cats])
            parts.append(oh)
        if self.disc_cats and "disclosureClass" in df.columns:
            d = df["disclosureClass"].astype(str).to_numpy()
            oh = np.column_stack([(d == c).astype(np.float32) for c in self.disc_cats])
            parts.append(oh)
        if not parts:
            return np.zeros((len(df), 0), dtype=np.float32)
        return np.hstack(parts).astype(np.float32)


class _SixHeadStudent:
    """6 lightweight heads predicting Qwen-14B fields on [bge-m3, KAP, source, class].

    Supports:
      - ``linear``: Ridge + LogisticRegression (baseline)
      - ``mlp``: 2-layer ReLU MLP (128->32) for non-linear KAP x text interactions
      - ``mlp_blend``: 50/50 blend of Linear + 2-layer MLP (best variance/bias tradeoff, <2MB pure-math export)
    """

    def __init__(
        self,
        ridge_alpha: float = 15.0,
        logreg_c: float = 0.5,
        student_kind: str = "linear",
        random_state: int = 42,
    ) -> None:
        self.ridge_alpha = float(ridge_alpha)
        self.logreg_c = float(logreg_c)
        self.student_kind = str(student_kind).lower()
        self.random_state = int(random_state)
        self.meta_enc = _TabularMetaEncoder()
        self.models: dict[str, Any] = {}
        self.mlp_models: dict[str, Any] = {}

    def _build_X(self, df: pd.DataFrame, emb: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            self.meta_enc.fit(df)
        meta = self.meta_enc.transform(df)
        if emb.shape[1] > 0 and meta.shape[1] > 0:
            return np.hstack([emb, meta]).astype(np.float32)
        return emb if emb.shape[1] > 0 else meta

    def fit(self, df: pd.DataFrame, emb: np.ndarray) -> "_SixHeadStudent":
        X = self._build_X(df, emb, fit=True)
        use_lin = self.student_kind in ("linear", "mlp_blend")
        use_mlp = self.student_kind in ("mlp", "mlp_blend") and len(X) >= 120

        for col, kind, lo, hi in LLM_RAW_TARGETS:
            y = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            if kind == "clf":
                yb = (y >= 0.5).astype(np.int64)
                if len(np.unique(yb)) < 2:
                    const_val = float(np.mean(yb))
                    if use_lin:
                        self.models[col] = const_val
                    if use_mlp:
                        self.mlp_models[col] = const_val
                else:
                    if use_lin:
                        clf = LogisticRegression(C=self.logreg_c, max_iter=300, solver="lbfgs")
                        clf.fit(X, yb)
                        self.models[col] = clf
                    if use_mlp:
                        mclf = MLPClassifier(
                            hidden_layer_sizes=(128, 32),
                            activation="relu",
                            alpha=0.05,
                            batch_size=min(256, max(32, len(X) // 8)),
                            learning_rate_init=1e-3,
                            max_iter=60,
                            early_stopping=True,
                            validation_fraction=0.12,
                            n_iter_no_change=6,
                            random_state=self.random_state,
                        )
                        mclf.fit(X, yb)
                        self.mlp_models[col] = mclf
            else:
                yc = np.clip(y, lo, hi)
                if use_lin:
                    reg = Ridge(alpha=self.ridge_alpha)
                    reg.fit(X, yc)
                    self.models[col] = reg
                if use_mlp:
                    mreg = MLPRegressor(
                        hidden_layer_sizes=(128, 32),
                        activation="relu",
                        alpha=0.05,
                        batch_size=min(256, max(32, len(X) // 8)),
                        learning_rate_init=1e-3,
                        max_iter=60,
                        early_stopping=True,
                        validation_fraction=0.12,
                        n_iter_no_change=6,
                        random_state=self.random_state,
                    )
                    mreg.fit(X, yc)
                    self.mlp_models[col] = mreg
        return self

    def predict_dict(self, df: pd.DataFrame, emb: np.ndarray) -> dict[str, np.ndarray]:
        X = self._build_X(df, emb, fit=False)
        preds: dict[str, np.ndarray] = {}
        for col, kind, lo, hi in LLM_RAW_TARGETS:
            lin_p: np.ndarray | None = None
            mlp_p: np.ndarray | None = None

            if col in self.models:
                m = self.models[col]
                if kind == "clf":
                    lin_p = np.full(len(df), m, dtype=np.float32) if isinstance(m, float) else m.predict_proba(X)[:, 1].astype(np.float32)
                else:
                    lin_p = np.clip(m.predict(X), lo, hi).astype(np.float32)

            if col in self.mlp_models:
                mm = self.mlp_models[col]
                if kind == "clf":
                    mlp_p = np.full(len(df), mm, dtype=np.float32) if isinstance(mm, float) else mm.predict_proba(X)[:, 1].astype(np.float32)
                else:
                    mlp_p = np.clip(mm.predict(X), lo, hi).astype(np.float32)

            if lin_p is not None and mlp_p is not None:
                p = (0.5 * lin_p + 0.5 * mlp_p).astype(np.float32)
            elif mlp_p is not None:
                p = mlp_p
            else:
                p = lin_p if lin_p is not None else np.zeros(len(df), dtype=np.float32)
            preds[col] = p

        preds["llm_impact_signed"] = (
            preds["llm_direction"]
            * preds["llm_materiality"]
            * (1.0 + 0.5 * preds["llm_surprise"])
            * (1.0 - 0.35 * preds["llm_priced_in"])
            * (0.5 + 0.25 * preds["llm_confidence"])
        ).astype(np.float32)
        return preds

    def export_json(self, output_path: str | Path) -> Path:
        """Export exact scaler/vocab + linear/MLP weights as compact JSON for pure-math C# inference."""
        import json

        payload: dict[str, Any] = {
            "student_kind": self.student_kind,
            "num_cols": list(self.meta_enc.num_cols),
            "scaler_mean": self.meta_enc.scaler.mean_.tolist() if self.meta_enc.num_cols else [],
            "scaler_scale": self.meta_enc.scaler.scale_.tolist() if self.meta_enc.num_cols else [],
            "src_cats": list(self.meta_enc.src_cats),
            "disc_cats": list(self.meta_enc.disc_cats),
            "heads": {},
        }
        for col, kind, lo, hi in LLM_RAW_TARGETS:
            h: dict[str, Any] = {"kind": kind, "lo": lo, "hi": hi}
            if col in self.models:
                m = self.models[col]
                if isinstance(m, float):
                    h["linear_const"] = m
                else:
                    h["linear_coef"] = np.asarray(m.coef_, dtype=np.float32).ravel().tolist()
                    h["linear_intercept"] = float(np.asarray(m.intercept_, dtype=np.float32).ravel()[0])
            if col in self.mlp_models:
                mm = self.mlp_models[col]
                if isinstance(mm, float):
                    h["mlp_const"] = mm
                else:
                    h["mlp_coefs"] = [np.asarray(w, dtype=np.float32).round(6).tolist() for w in mm.coefs_]
                    h["mlp_intercepts"] = [np.asarray(b, dtype=np.float32).round(6).tolist() for b in mm.intercepts_]
            payload["heads"][col] = h

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        return out


def generate_causal_distilled_df(
    head_df: pd.DataFrame,
    target_col: str,
    label_end_col: str,
    train_cfg: TrainingConfig,
    teacher_pool_df: pd.DataFrame | None = None,
    student_kind: str = "linear",
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Produce a copy of `head_df` where all `llm_*` columns are strictly causal student OOF predictions.

    Returns (distilled_head_df, fidelity_metrics_by_field) measured strictly on Walk-Forward test folds.
    """
    import importlib

    m04 = importlib.import_module("pipeline.04_train_wf")

    work = head_df.copy().reset_index(drop=True)
    time_col = "entry_ts" if "entry_ts" in work.columns else ("decision_ts_utc" if "decision_ts_utc" in work.columns else "published_at_utc")
    work[time_col] = pd.to_datetime(work[time_col], utc=True).dt.as_unit("ns")
    work = work.sort_values(time_col, kind="mergesort").reset_index(drop=True)

    folds = m04.generate_walk_forward_splits(work[time_col], work[label_end_col], train_cfg)
    if not folds:
        return work, {}

    head_emb = _extract_emb_matrix(work)

    # Optional larger teacher pool (all historical ticker news with Qwen-14B labels)
    use_pool = (
        teacher_pool_df is not None
        and len(teacher_pool_df) > len(work)
        and "published_at_utc" in teacher_pool_df.columns
        and "emb_vec" in teacher_pool_df.columns
    )
    if use_pool:
        pool = teacher_pool_df.copy().reset_index(drop=True)
        pool["_ts"] = pd.to_datetime(pool["published_at_utc"], utc=True).dt.as_unit("ns")
        pool_emb = _extract_emb_matrix(pool)
    else:
        pool = None
        pool_emb = None

    # Initialize distilled predictions with zeros; fill every fold's test/calib strictly causally,
    # and fill earlier rows via chronological 3-block expanding OOF so LightGBM sees realistic student noise.
    distilled_cols: dict[str, np.ndarray] = {c: np.zeros(len(work), dtype=np.float32) for c in LLM_ALL_COLS}
    test_true: dict[str, list[np.ndarray]] = {c: [] for c in LLM_ALL_COLS}
    test_pred: dict[str, list[np.ndarray]] = {c: [] for c in LLM_ALL_COLS}

    # First pass: expanding chronological OOF over the early history (before first test fold)
    first_train_end = folds[0].train_end_ts
    early_idx = np.flatnonzero((work[time_col] <= first_train_end).to_numpy())
    if len(early_idx) >= 200:
        n_blocks = 4
        blocks = np.array_split(early_idx, n_blocks)
        for b_i in range(n_blocks):
            val_b = blocks[b_i]
            tr_b = np.concatenate(blocks[:b_i]) if b_i > 0 else blocks[0]
            if len(tr_b) < 50:
                continue
            st = _SixHeadStudent(student_kind=student_kind).fit(work.iloc[tr_b], head_emb[tr_b])
            pr = st.predict_dict(work.iloc[val_b], head_emb[val_b])
            for c in LLM_ALL_COLS:
                distilled_cols[c][val_b] = pr[c]

    # Walk-Forward folds: fit strictly on <= fold.train_end_ts, predict calib + test strictly OOS
    for fold in folds:
        if use_pool and pool is not None and pool_emb is not None:
            p_mask = (pool["_ts"] <= fold.train_end_ts).to_numpy()
            p_idx = np.flatnonzero(p_mask)
            if len(p_idx) >= 200:
                student = _SixHeadStudent(student_kind=student_kind).fit(pool.iloc[p_idx], pool_emb[p_idx])
            else:
                student = _SixHeadStudent(student_kind=student_kind).fit(work.iloc[fold.train_idx], head_emb[fold.train_idx])
        else:
            student = _SixHeadStudent(student_kind=student_kind).fit(work.iloc[fold.train_idx], head_emb[fold.train_idx])

        oos_idx = np.concatenate([fold.calib_idx, fold.test_idx])
        pr_oos = student.predict_dict(work.iloc[oos_idx], head_emb[oos_idx])
        for c in LLM_ALL_COLS:
            distilled_cols[c][oos_idx] = pr_oos[c]

        pr_test = student.predict_dict(work.iloc[fold.test_idx], head_emb[fold.test_idx])
        for c in LLM_ALL_COLS:
            y_true = pd.to_numeric(work.iloc[fold.test_idx][c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            test_true[c].append(y_true)
            test_pred[c].append(pr_test[c].astype(np.float64))

    for c in LLM_ALL_COLS:
        work[c] = distilled_cols[c]

    # Compute OOS teacher-vs-student fidelity metrics
    fidelity: dict[str, dict[str, float]] = {}
    for c in LLM_ALL_COLS:
        yt = np.concatenate(test_true[c]) if test_true[c] else np.array([])
        yp = np.concatenate(test_pred[c]) if test_pred[c] else np.array([])
        if len(yt) < 10:
            continue
        rho = float(spearmanr(yt, yp).statistic) if (np.std(yt) > 0 and np.std(yp) > 0) else 0.0
        r2 = float(r2_score(yt, yp)) if np.std(yt) > 0 else 0.0
        mae = float(np.mean(np.abs(yt - yp)))
        m: dict[str, float] = {"spearman": rho, "r2": r2, "mae": mae}
        if c == "llm_is_catalyst":
            yb = (yt >= 0.5).astype(int)
            if len(np.unique(yb)) == 2:
                m["auc"] = float(roc_auc_score(yb, yp))
                m["acc"] = float(np.mean((yp >= 0.5).astype(int) == yb))
        fidelity[c] = m

    return work, fidelity


def make_no_llm_df(head_df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `head_df` with all `llm_*` columns dropped (pure no-LLM ablation)."""
    drop_cols = [c for c in LLM_ALL_COLS if c in head_df.columns]
    return head_df.drop(columns=drop_cols).copy()


def _extract_key_metrics(report: Any, sc5_gate: dict[str, Any] | None = None) -> dict[str, Any]:
    """Pull compact comparison metrics from an AblationReport + SC-5 production gate."""
    fh = report.variant_metrics.get("full_hybrid")
    res: dict[str, Any] = {
        "auc": float(fh.auc_up) if fh else 0.0,
        "brier": float(fh.brier_up) if fh else 1.0,
        "sc5_n": 0,
        "sc5_hit10": 0.0,
        "sc5_pf": 0.0,
        "sc5_ret": 0.0,
        "sc5_folds": "0/0",
        "sc5_alpha_bps": 0.0,
        "veto_n": 0,
        "veto_pf": 0.0,
        "veto_ret": 0.0,
    }
    for row in getattr(report, "super_consensus", []):
        if "SC-5" in str(row.get("tier", "")):
            res["sc5_n"] = int(row.get("n_trades", 0))
            res["sc5_hit10"] = float(row.get("hit_10", 0.0))
            res["sc5_pf"] = float(row.get("profit_factor", 0.0))
            res["sc5_ret"] = float(row.get("total_return", 0.0))
            break
    for row in getattr(report, "sniper_confluence", []):
        if "Hard Veto" in str(row.get("layer", "")):
            res["veto_n"] = int(row.get("n_trades", 0))
            res["veto_pf"] = float(row.get("profit_factor", 0.0))
            res["veto_ret"] = float(row.get("total_return", 0.0))
            break
    if sc5_gate and "sc5" in sc5_gate and "green_base" in sc5_gate:
        pf_pos = int(sc5_gate.get("profitable_folds", 0))
        pf_tot = int(sc5_gate.get("active_folds", 0))
        res["sc5_folds"] = f"{pf_pos}/{pf_tot}"
        res["sc5_alpha_bps"] = float(sc5_gate["sc5"].get("avg_net_bps", 0.0)) - float(
            sc5_gate["green_base"].get("avg_net_bps", 0.0)
        )
    return res


def run_distillation_audit(
    head_name: str,
    head_df: pd.DataFrame,
    target_col: str,
    label_end_col: str,
    ohlcv_df: pd.DataFrame,
    horizon_bars: int,
    train_cfg: TrainingConfig,
    bt_cfg: BacktestConfig,
    teacher_pool_df: pd.DataFrame | None = None,
    eod_cap_time: str = "17:50",
    tz_name: str = "Europe/Istanbul",
    ticker_bars: dict[str, Any] | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run 3-way end-to-end Walk-Forward comparison: Teacher (Qwen-14B) vs Distilled Student vs No-LLM."""
    import importlib

    m04 = importlib.import_module("pipeline.04_train_wf")
    m05 = importlib.import_module("pipeline.05_backtest")

    shared_bars = ticker_bars or m05.build_ticker_bars_index(ohlcv_df, tz_name=tz_name)

    print(f"\n[{head_name}] Step 1/4: Training strictly causal 6-head student models...")
    distilled_df, fidelity = generate_causal_distilled_df(
        head_df=head_df,
        target_col=target_col,
        label_end_col=label_end_col,
        train_cfg=train_cfg,
        teacher_pool_df=teacher_pool_df,
    )
    no_llm_df = make_no_llm_df(head_df)

    # Note: tech_only is identical across all 3 conditions, so we train it once and reuse!
    print(f"[{head_name}] Step 2/4: Training shared tech_only + Teacher (Qwen-14B) full_hybrid...")
    wf_teacher = m04.train_ablation_suite(
        df=head_df,
        target_col=target_col,
        label_end_col=label_end_col,
        cfg=train_cfg,
        variants=("tech_only", "full_hybrid"),
    )
    rep_teacher = m05.run_ablation_backtest(
        ablation_results=wf_teacher,
        ohlcv_df=ohlcv_df,
        horizon_bars=horizon_bars,
        cfg=bt_cfg,
        eod_cap_time=eod_cap_time,
        tz_name=tz_name,
    )

    print(f"[{head_name}] Step 3/4: Training Distilled Student (Local Zero-LLM ONNX) tech_only + full_hybrid...")
    wf_student = m04.train_ablation_suite(
        df=distilled_df,
        target_col=target_col,
        label_end_col=label_end_col,
        cfg=train_cfg,
        variants=("tech_only", "full_hybrid"),
    )
    rep_student = m05.run_ablation_backtest(
        ablation_results=wf_student,
        ohlcv_df=ohlcv_df,
        horizon_bars=horizon_bars,
        cfg=bt_cfg,
        eod_cap_time=eod_cap_time,
        tz_name=tz_name,
    )

    print(f"[{head_name}] Step 4/4: Training No-LLM baseline tech_only + full_hybrid...")
    wf_nollm = m04.train_ablation_suite(
        df=no_llm_df,
        target_col=target_col,
        label_end_col=label_end_col,
        cfg=train_cfg,
        variants=("tech_only", "full_hybrid"),
    )
    rep_nollm = m05.run_ablation_backtest(
        ablation_results=wf_nollm,
        ohlcv_df=ohlcv_df,
        horizon_bars=horizon_bars,
        cfg=bt_cfg,
        eod_cap_time=eod_cap_time,
        tz_name=tz_name,
    )

    summary = {
        "head": head_name,
        "fidelity": fidelity,
        "teacher": _extract_key_metrics(rep_teacher, getattr(rep_teacher, "sc5_validation", None)),
        "distilled_student": _extract_key_metrics(rep_student, getattr(rep_student, "sc5_validation", None)),
        "no_llm": _extract_key_metrics(rep_nollm, getattr(rep_nollm, "sc5_validation", None)),
    }

    # Render crisp markdown report
    lines = [
        f"# Knowledge Distillation Loss Audit — `{head_name}`",
        "",
        "## 1. Per-Field Student Fidelity (Strictly OOS vs Qwen2.5-14B Teacher)",
        "",
        "| Field | Spearman $\\rho$ | $R^2$ | MAE | Binary AUC / Acc |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for col, fm in fidelity.items():
        extra = f"{fm['auc']:.3f} / {fm['acc']:.1%}" if "auc" in fm else "-"
        lines.append(
            f"| `{col}` | **{fm['spearman']:.3f}** | {fm['r2']:.3f} | {fm['mae']:.3f} | {extra} |"
        )

    lines.extend(
        [
            "",
            "## 2. End-to-End Trading Impact (Walk-Forward OOF, 24 bps RT)",
            "",
            "| Mode | Full Hybrid AUC | SC-5 Trades | SC-5 Bot Hit (+1%) | SC-5 PF | SC-5 Net | SC-5 Folds | SC-5 Alpha (bps) | Hard Veto N | Hard Veto PF | Hard Veto Net |",
            "| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, key in [
        ("Teacher (Qwen-14B)", "teacher"),
        ("**Distilled Student (100% Local ONNX)**", "distilled_student"),
        ("No-LLM Baseline (Zeroed)", "no_llm"),
    ]:
        m = summary[key]
        lines.append(
            f"| {label} | {m['auc']:.4f} | {m['sc5_n']} | {m['sc5_hit10']:.2%} | **{m['sc5_pf']:.3f}** | "
            f"{m['sc5_ret']:+.2%} | {m['sc5_folds']} | {m['sc5_alpha_bps']:+.1f} | "
            f"{m['veto_n']} | **{m['veto_pf']:.3f}** | {m['veto_ret']:+.2%} |"
        )

    md_text = "\n".join(lines) + "\n"
    print("\n" + md_text)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"distill_audit_{head_name}.md").write_text(md_text, encoding="utf-8")

    return summary
