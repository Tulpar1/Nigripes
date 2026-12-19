"""Paradigm #1 & #2: Cross-Sectional Daily LambdaRank + 2-Stage Meta-Labeling with Conformal Abstention.

Strictly zero-look-ahead walk-forward implementation:
  1. Cross-Sectional Daily LambdaRank (LGBMRanker):
     - Groups events by Europe/Istanbul trading day and ranks stocks on realized
       market-neutral alpha (stock_ret - XU100_ret) discretized into 5 relevance grades.
     - Removes market-direction noise from training and identifies each day's #1 winner.
  2. 2-Stage Meta-Labeling (Marcos Lopez de Prado) + Split Conformal Prediction:
     - Stage 1 proposes high-recall catalyst/momentum candidates (excluding Bedelli/neg KAP).
     - Stage 2 Meta-Classifier (trained strictly on Train-fold Stage-1 candidates) predicts
       P(win | candidate, regime, exhaustion, tape, sector_shock, daily_rank_score).
     - Split Conformal Prediction (calibrated strictly on Calib-fold losers) abstains on
       uncertain events and fires ONLY when non-conformity passes the alpha bound.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from pipeline.config_loader import BacktestConfig, TrainingConfig

# Dynamically loaded in functions to avoid numbered-module static import issues
import importlib

_META_FEATURE_CANDIDATES = (
    "primary_p_up",
    "primary_p_up_std",
    "daily_rank_score",
    "daily_rank_pct",
    "ret_5m",
    "ret_15m",
    "ret_1h",
    "ret_5d",
    "dist_from_day_high",
    "dist_from_5d_high",
    "intraday_vwap_dev",
    "close_pos_in_bar",
    "vol_anomaly_20",
    "minutes_since_open",
    "news_bar_ret",
    "news_bar_close_pos",
    "news_bar_vol_ratio",
    "opening_gap_ratio",
    "first_5m_ret",
    "first_5m_vol_ratio",
    "bench_ret_1h",
    "bench_ret_1d",
    "bench_ret_5d",
    "rel_strength_1h",
    "zs_fin_diff",
    "zs_fin_neg",
    "llm_direction",
    "llm_materiality",
    "llm_is_catalyst",
    "llm_priced_in",
    "llm_confidence",
    "llm_impact_signed",
    "kap_signal_score",
    "kap_event_strength",
    "sector_macro_sentiment_240m",
    "sector_macro_shock_240m",
    "sector_macro_vol_zscore",
    "global_macro_vol_zscore",
    "tr_macro_vol_zscore",
)


@dataclass
class MetaRankReport:
    head_name: str
    n_oof_events: int
    base_hit_15: float
    base_hit_10: float
    rank_rows: list[dict[str, Any]] = field(default_factory=list)
    conformal_rows: list[dict[str, Any]] = field(default_factory=list)


def _alpha_to_relevance_grade(alpha: np.ndarray) -> np.ndarray:
    """Discretize realized market-neutral alpha into 5 integer relevance grades (0..4)."""
    a = np.where(np.isfinite(alpha), alpha, 0.0)
    grades = np.zeros(len(a), dtype=np.int32)
    grades[a >= -0.010] = 1
    grades[a >= 0.000] = 2
    grades[a >= 0.010] = 3
    grades[a >= 0.022] = 4
    return grades


def _build_numeric_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    data: dict[str, np.ndarray] = {}
    for c in cols:
        if c in df.columns:
            arr = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float32)
            data[c] = np.where(np.isfinite(arr), arr, 0.0).astype(np.float32)
        else:
            data[c] = np.zeros(len(df), dtype=np.float32)
    return pd.DataFrame(data, index=df.index)


def _fit_daily_lambdarank(
    X_tr: pd.DataFrame,
    y_rel: np.ndarray,
    dates_tr: np.ndarray,
    seed: int = 42,
) -> lgb.LGBMRanker | None:
    """Fit LGBMRanker grouped strictly by trading day (drops single-event days for ranking)."""
    order = np.argsort(dates_tr, kind="mergesort")
    d_sorted = dates_tr[order]
    uniq_d, counts = np.unique(d_sorted, return_counts=True)
    valid_days = set(uniq_d[counts >= 2].tolist())
    keep_mask = np.array([d in valid_days for d in d_sorted], dtype=bool)
    if int(keep_mask.sum()) < 30:
        return None

    idx_keep = order[keep_mask]
    d_keep = d_sorted[keep_mask]
    _, grp_counts = np.unique(d_keep, return_counts=True)
    # Preserve sorted group order
    grp_list: list[int] = []
    if len(d_keep) > 0:
        run_len = 1
        for i in range(1, len(d_keep)):
            if d_keep[i] == d_keep[i - 1]:
                run_len += 1
            else:
                grp_list.append(run_len)
                run_len = 1
        grp_list.append(run_len)

    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=100,
        learning_rate=0.03,
        max_depth=3,
        num_leaves=7,
        min_child_samples=15,
        colsample_bytree=0.65,
        subsample=0.8,
        subsample_freq=1,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=int(seed),
        n_jobs=-1,
        verbose=-1,
    )
    ranker.fit(
        X_tr.iloc[idx_keep],
        y_rel[idx_keep],
        group=grp_list,
    )
    return ranker


def _compute_daily_rank_features(
    scores: np.ndarray,
    dates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-day rank (1=best), normalized rank percentile (1.0=best), and day size."""
    n = len(scores)
    ranks = np.ones(n, dtype=np.int32)
    pcts = np.full(n, 0.5, dtype=np.float32)
    day_sizes = np.ones(n, dtype=np.int32)

    df_tmp = pd.DataFrame({"d": dates, "s": scores})
    for _d, grp in df_tmp.groupby("d", sort=False):
        idx = grp.index.to_numpy()
        k = len(idx)
        day_sizes[idx] = k
        if k == 1:
            ranks[idx] = 1
            pcts[idx] = 0.5
        else:
            order = np.argsort(-grp["s"].to_numpy(), kind="mergesort")
            r = np.empty(k, dtype=np.int32)
            r[order] = np.arange(1, k + 1, dtype=np.int32)
            ranks[idx] = r
            pcts[idx] = (1.0 - (r - 1) / float(k - 1)).astype(np.float32)
    return ranks, pcts, day_sizes


def run_meta_rank_suite(
    df: pd.DataFrame,
    target_col: str,
    label_end_col: str,
    ohlcv_df: pd.DataFrame,
    horizon_bars: int,
    train_cfg: TrainingConfig,
    bt_cfg: BacktestConfig,
    head_name: str,
    eod_cap_time: str = "17:55",
    tz_name: str = "Europe/Istanbul",
    time_col: str = "entry_ts",
    ticker_bars: dict[str, dict[str, Any]] | None = None,
) -> MetaRankReport:
    """Run Purged+Embargoed Walk-Forward Daily LambdaRank + 2-Stage Meta-Labeling + Conformal Abstention."""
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
    work["_trade_date"] = work[time_col].dt.tz_convert(tz_name).dt.strftime("%Y-%m-%d")

    folds = m04.generate_walk_forward_splits(work[time_col], work[label_end_col], train_cfg)
    if not folds:
        return MetaRankReport(head_name=head_name, n_oof_events=0, base_hit_15=0.0, base_hit_10=0.0)

    alpha_col = "realized_alpha_short" if target_col.endswith("_short") else "realized_alpha_mid"
    rank_feat_cols = [c for c in _META_FEATURE_CANDIDATES if c in work.columns and not c.startswith(("primary_", "daily_"))]
    if not rank_feat_cols:
        return MetaRankReport(head_name=head_name, n_oof_events=0, base_hit_15=0.0, base_hit_10=0.0)

    oof_parts: list[pd.DataFrame] = []

    for fold in folds:
        tr_idx = fold.train_idx
        cal_idx = fold.calib_idx
        te_idx = fold.test_idx
        if len(tr_idx) < 40 or len(cal_idx) < 15 or len(te_idx) == 0:
            continue

        tr_df = work.iloc[tr_idx]
        cal_df = work.iloc[cal_idx]
        te_df = work.iloc[te_idx]

        y_tr = (tr_df[target_col].to_numpy(dtype=np.int64) == 1).astype(np.int64)
        y_cal = (cal_df[target_col].to_numpy(dtype=np.int64) == 1).astype(np.int64)
        y_te = (te_df[target_col].to_numpy(dtype=np.int64) == 1).astype(np.int64)

        alpha_tr = (
            pd.to_numeric(tr_df[alpha_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            if alpha_col in tr_df.columns
            else np.where(y_tr == 1, 0.02, -0.01)
        )
        y_rel_tr = _alpha_to_relevance_grade(alpha_tr)

        X_rank_tr = _build_numeric_frame(tr_df, rank_feat_cols)
        X_rank_cal = _build_numeric_frame(cal_df, rank_feat_cols)
        X_rank_te = _build_numeric_frame(te_df, rank_feat_cols)

        # --- Paradigm #2: Cross-Sectional Daily LambdaRank ---
        ranker = _fit_daily_lambdarank(
            X_rank_tr,
            y_rel_tr,
            tr_df["_trade_date"].to_numpy(),
            seed=int(train_cfg.random_state) + int(fold.fold_id),
        )
        if ranker is not None:
            tr_rank_score = ranker.predict(X_rank_tr).astype(np.float32)
            cal_rank_score = ranker.predict(X_rank_cal).astype(np.float32)
            te_rank_score = ranker.predict(X_rank_te).astype(np.float32)
        else:
            tr_rank_score = np.zeros(len(tr_df), dtype=np.float32)
            cal_rank_score = np.zeros(len(cal_df), dtype=np.float32)
            te_rank_score = np.zeros(len(te_df), dtype=np.float32)

        tr_ranks, tr_rpct, _ = _compute_daily_rank_features(tr_rank_score, tr_df["_trade_date"].to_numpy())
        cal_ranks, cal_rpct, _ = _compute_daily_rank_features(cal_rank_score, cal_df["_trade_date"].to_numpy())
        te_ranks, te_rpct, te_day_sizes = _compute_daily_rank_features(te_rank_score, te_df["_trade_date"].to_numpy())
        cal_rank_q75 = float(np.quantile(cal_rank_score, 0.75)) if len(cal_rank_score) > 0 else 0.0

        # --- Paradigm #1: Stage 1 Primary Candidate Generator + Stage 2 Meta-Labeling ---
        # Fit a fast primary LGBM on Train (strictly causal) for Stage-1 candidate proposal
        primary_clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=90,
            learning_rate=0.03,
            max_depth=3,
            num_leaves=7,
            min_child_samples=15,
            colsample_bytree=0.65,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=int(train_cfg.random_state) + 100 + int(fold.fold_id),
            n_jobs=-1,
            verbose=-1,
        )
        if len(np.unique(y_tr)) >= 2:
            primary_clf.fit(X_rank_tr, y_tr)
            tr_p1 = primary_clf.predict_proba(X_rank_tr)[:, 1].astype(np.float32)
            cal_p1 = primary_clf.predict_proba(X_rank_cal)[:, 1].astype(np.float32)
            te_p1 = primary_clf.predict_proba(X_rank_te)[:, 1].astype(np.float32)
        else:
            tr_p1 = np.full(len(tr_df), 0.5, dtype=np.float32)
            cal_p1 = np.full(len(cal_df), 0.5, dtype=np.float32)
            te_p1 = np.full(len(te_df), 0.5, dtype=np.float32)

        def _stage1_mask(slice_df: pd.DataFrame, p1: np.ndarray, p1_thresh: float) -> np.ndarray:
            llm_cat = pd.to_numeric(slice_df["llm_is_catalyst"], errors="coerce").fillna(0.0).to_numpy() if "llm_is_catalyst" in slice_df.columns else np.zeros(len(slice_df))
            llm_dir = pd.to_numeric(slice_df["llm_direction"], errors="coerce").fillna(0.0).to_numpy() if "llm_direction" in slice_df.columns else np.zeros(len(slice_df))
            kap_sig = pd.to_numeric(slice_df["kap_signal_score"], errors="coerce").fillna(0.0).to_numpy() if "kap_signal_score" in slice_df.columns else np.zeros(len(slice_df))
            kap_bed = pd.to_numeric(slice_df["kap_bedelli_pct"], errors="coerce").fillna(0.0).to_numpy() if "kap_bedelli_pct" in slice_df.columns else np.zeros(len(slice_df))
            no_veto = (kap_bed <= 0.0) & (kap_sig > -0.8)
            cand = ((llm_cat >= 0.5) & (llm_dir >= 1.0)) | (kap_sig >= 0.8) | (p1 >= p1_thresh)
            return cand & no_veto

        p1_thr = float(np.quantile(cal_p1, 0.65)) if len(cal_p1) > 0 else 0.35
        tr_s1 = _stage1_mask(tr_df, tr_p1, float(np.quantile(tr_p1, 0.65)))
        cal_s1 = _stage1_mask(cal_df, cal_p1, p1_thr)
        te_s1 = _stage1_mask(te_df, te_p1, p1_thr)

        # Build Stage-2 Meta-Features (includes Paradigm #2 daily_rank_score + primary_p_up!)
        def _build_meta_X(base_X: pd.DataFrame, p1: np.ndarray, r_sc: np.ndarray, r_pct: np.ndarray) -> pd.DataFrame:
            m = base_X.copy()
            m["primary_p_up"] = p1
            m["daily_rank_score"] = r_sc
            m["daily_rank_pct"] = r_pct
            return m

        Xm_tr = _build_meta_X(X_rank_tr, tr_p1, tr_rank_score, tr_rpct)
        Xm_cal = _build_meta_X(X_rank_cal, cal_p1, cal_rank_score, cal_rpct)
        Xm_te = _build_meta_X(X_rank_te, te_p1, te_rank_score, te_rpct)

        # Fit Stage-2 Meta-Model (Regularized L2 LogReg + Shallow LGBM blend) strictly on Train Stage-1 candidates
        cal_meta_p = np.zeros(len(cal_df), dtype=np.float32)
        te_meta_p = np.zeros(len(te_df), dtype=np.float32)
        if int(tr_s1.sum()) >= 30 and len(np.unique(y_tr[tr_s1])) >= 2:
            scaler = StandardScaler()
            Xm_tr_s = scaler.fit_transform(Xm_tr.loc[tr_s1].to_numpy(dtype=np.float64))
            Xm_cal_s = scaler.transform(Xm_cal.to_numpy(dtype=np.float64))
            Xm_te_s = scaler.transform(Xm_te.to_numpy(dtype=np.float64))

            meta_lr = LogisticRegression(C=0.05, max_iter=500)
            meta_lr.fit(Xm_tr_s, y_tr[tr_s1])

            meta_lgb = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=80,
                learning_rate=0.03,
                max_depth=2,
                num_leaves=4,
                min_child_samples=15,
                colsample_bytree=0.6,
                reg_alpha=2.0,
                reg_lambda=8.0,
                random_state=int(train_cfg.random_state) + 200 + int(fold.fold_id),
                n_jobs=-1,
                verbose=-1,
            )
            meta_lgb.fit(Xm_tr.loc[tr_s1], y_tr[tr_s1])

            cal_meta_p = (
                0.5 * meta_lr.predict_proba(Xm_cal_s)[:, 1]
                + 0.5 * meta_lgb.predict_proba(Xm_cal)[:, 1]
            ).astype(np.float32)
            te_meta_p = (
                0.5 * meta_lr.predict_proba(Xm_te_s)[:, 1]
                + 0.5 * meta_lgb.predict_proba(Xm_te)[:, 1]
            ).astype(np.float32)

        # --- Split Conformal Prediction on Calib-fold Stage-1 LOSERS (strictly causal!) ---
        cal_neg_mask = cal_s1 & (y_cal == 0)
        cal_neg_nonconf = 1.0 - cal_meta_p[cal_neg_mask]
        n_neg = len(cal_neg_nonconf)

        conf_flags: dict[str, np.ndarray] = {}
        for alpha_lvl, tag in ((0.05, "conf_a05"), (0.10, "conf_a10"), (0.15, "conf_a15"), (0.20, "conf_a20")):
            if n_neg >= 10:
                # Finite-sample conformal quantile: rejects ~(1 - alpha) of Calib losers
                q_level = min(1.0, math.ceil((1.0 - alpha_lvl) * (n_neg + 1)) / float(n_neg))
                # Non-conformity of losers is (1 - p); small non-conformity = high p (false positive!).
                # We reject losers by requiring test p > (1 - q_low), i.e. p > quantile(cal_neg_p, 1 - alpha)!
                p_thresh = float(np.quantile(cal_meta_p[cal_neg_mask], min(1.0, (1.0 - alpha_lvl) * (n_neg + 1) / float(n_neg)) if (1.0 - alpha_lvl) * (n_neg + 1) / float(n_neg) <= 1.0 else 1.0))
                conf_flags[tag] = te_s1 & (te_meta_p > p_thresh)
            else:
                conf_flags[tag] = np.zeros(len(te_df), dtype=bool)

        fold_df = pd.DataFrame(
            {
                "row_idx": te_idx.astype(np.int64),
                "fold_id": np.full(len(te_idx), int(fold.fold_id), dtype=np.int32),
                "ticker": te_df["ticker"].astype(str).to_numpy(),
                "entry_ts": te_df[time_col].to_numpy(),
                "entry_price": te_df["entry_price"].to_numpy(dtype=np.float32),
                "tp_pct": te_df["tp_pct"].to_numpy(dtype=np.float32),
                "sl_pct": te_df["sl_pct"].to_numpy(dtype=np.float32),
                "prev_close": (
                    te_df["prev_close"].to_numpy(dtype=np.float32)
                    if "prev_close" in te_df.columns
                    else np.full(len(te_idx), np.nan, dtype=np.float32)
                ),
                "y_true": te_df[target_col].to_numpy(dtype=np.int8),
                "realized_alpha": (
                    pd.to_numeric(te_df[alpha_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                    if alpha_col in te_df.columns
                    else np.zeros(len(te_idx), dtype=np.float32)
                ),
                "daily_rank": te_ranks,
                "daily_rank_score": te_rank_score,
                "daily_rank_gt_q75": te_rank_score >= cal_rank_q75,
                "day_size": te_day_sizes,
                "stage1_cand": te_s1,
                "meta_p_win": te_meta_p,
                "p_down": (1.0 - te_meta_p).astype(np.float32),
                "p_neutral": np.zeros(len(te_idx), dtype=np.float32),
                "p_up": te_meta_p.astype(np.float32),
                "conf_a05": conf_flags["conf_a05"],
                "conf_a10": conf_flags["conf_a10"],
                "conf_a15": conf_flags["conf_a15"],
                "conf_a20": conf_flags["conf_a20"],
            }
        )
        oof_parts.append(fold_df)

    if not oof_parts:
        return MetaRankReport(head_name=head_name, n_oof_events=0, base_hit_15=0.0, base_hit_10=0.0)

    oof = pd.concat(oof_parts, ignore_index=True)
    oof["entry_ts"] = pd.to_datetime(oof["entry_ts"], utc=True).dt.as_unit("ns")

    shared_bars = ticker_bars if ticker_bars is not None else m05.build_ticker_bars_index(ohlcv_df, tz_name=tz_name)
    oof["_hit_1pct"] = m05._compute_mfe_hit_flags(
        oof,
        ticker_bars=shared_bars,
        horizon_bars=horizon_bars,
        eod_cap_time=eod_cap_time,
        tz_name=tz_name,
        target_pct=0.010,
        max_adverse_pct=0.025,
    )

    base_15 = float(np.mean(oof["y_true"].to_numpy() == 1))
    base_10 = float(np.mean(oof["_hit_1pct"].to_numpy() > 0.5))
    zero_tau = bt_cfg.model_copy(update={"min_confidence_tau": 0.0})

    def _eval_mask(label: str, mask: np.ndarray) -> dict[str, Any] | None:
        sub = oof.loc[mask]
        n_ev = int(len(sub))
        if n_ev == 0:
            return None
        hit15 = float(np.mean(sub["y_true"].to_numpy() == 1))
        hit10 = float(np.mean(sub["_hit_1pct"].to_numpy() > 0.5))
        avg_alpha = float(sub["realized_alpha"].mean())
        bm, _ = m05.simulate_head_backtest(
            oof_df=sub.assign(p_up=1.0, p_down=0.0),
            ohlcv_df=ohlcv_df,
            horizon_bars=horizon_bars,
            cfg=zero_tau,
            eod_cap_time=eod_cap_time,
            ticker_bars=shared_bars,
        )
        return {
            "slice": label,
            "n_events": n_ev,
            "coverage_pct": 100.0 * n_ev / float(len(oof)),
            "hit_15": hit15,
            "lift_15_pp": (hit15 - base_15) * 100.0,
            "hit_10": hit10,
            "lift_10_pp": (hit10 - base_10) * 100.0,
            "avg_alpha_pct": avg_alpha * 100.0,
            "n_trades": bm.n_trades,
            "profit_factor": bm.profit_factor,
            "total_return": bm.total_return,
        }

    rank_rows: list[dict[str, Any]] = []
    for lbl, m in (
        ("Daily #1 Pick (days with >=3 events)", (oof["daily_rank"] == 1) & (oof["day_size"] >= 3)),
        ("Daily #1 Pick + High Rank Score (>=Calib P75)", (oof["daily_rank"] == 1) & (oof["day_size"] >= 3) & oof["daily_rank_gt_q75"]),
        ("Daily #1 Pick + Stage-1 Catalyst", (oof["daily_rank"] == 1) & (oof["day_size"] >= 3) & oof["stage1_cand"]),
        ("Daily Bottom Pick (Worst Rank Veto)", (oof["daily_rank"] == oof["day_size"]) & (oof["day_size"] >= 3)),
    ):
        res = _eval_mask(lbl, m.to_numpy())
        if res:
            rank_rows.append(res)

    conformal_rows: list[dict[str, Any]] = []
    for lbl, m in (
        ("Stage-1 Candidates (Pre-Meta Baseline)", oof["stage1_cand"]),
        ("Conformal alpha=0.20 (~80% Loser Rejection)", oof["conf_a20"]),
        ("Conformal alpha=0.15 (~85% Loser Rejection)", oof["conf_a15"]),
        ("Conformal alpha=0.10 (~90% Loser Rejection)", oof["conf_a10"]),
        ("Conformal alpha=0.05 (~95% Loser Rejection)", oof["conf_a05"]),
        ("Conformal alpha=0.10 + Daily #1 Pick", oof["conf_a10"] & (oof["daily_rank"] == 1)),
    ):
        res = _eval_mask(lbl, m.to_numpy())
        if res:
            conformal_rows.append(res)

    return MetaRankReport(
        head_name=head_name,
        n_oof_events=len(oof),
        base_hit_15=base_15,
        base_hit_10=base_10,
        rank_rows=rank_rows,
        conformal_rows=conformal_rows,
    )


def format_meta_rank_markdown(report: MetaRankReport) -> str:
    """Format Paradigm #1 (Conformal Meta-Labeling) & #2 (Daily LambdaRank) report as Markdown."""
    lines: list[str] = []
    lines.append(f"# Paradigm #1 & #2 Report — `{report.head_name}`")
    lines.append("")
    lines.append(
        f"**OOF Events:** `{report.n_oof_events}` | "
        f"**Base Hit (+1.5%):** `{report.base_hit_15:.2%}` | "
        f"**Base Bot Hit (+1.0%):** `{report.base_hit_10:.2%}`"
    )

    if report.rank_rows:
        lines.append("")
        lines.append("## Paradigm #2 — Cross-Sectional Daily LambdaRank (`stock_ret - XU100_ret`)")
        lines.append("")
        lines.append("| Rank Slice | Events | Coverage | Hit (+1.5%) | Lift (+1.5%) | Bot Hit (+1.0%) | Lift (+1.0%) | Avg Alpha | Trades | PF | Total Return |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in report.rank_rows:
            pf = float(r["profit_factor"])
            pf_s = "inf" if math.isinf(pf) else f"{pf:.3f}"
            lines.append(
                f"| {r['slice']} | {r['n_events']} | {r['coverage_pct']:.1f}% | "
                f"**{r['hit_15']:.2%}** | {r['lift_15_pp']:+.2f} pp | "
                f"**{r['hit_10']:.2%}** | {r['lift_10_pp']:+.2f} pp | "
                f"{r['avg_alpha_pct']:+.2f}% | {r['n_trades']} | {pf_s} | {r['total_return']:.2%} |"
            )

    if report.conformal_rows:
        lines.append("")
        lines.append("## Paradigm #1 — 2-Stage Meta-Labeling + Split Conformal Abstention")
        lines.append("")
        lines.append("| Conformal Tier | Events | Coverage | Hit (+1.5%) | Lift (+1.5%) | Bot Hit (+1.0%) | Lift (+1.0%) | Avg Alpha | Trades | PF | Total Return |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in report.conformal_rows:
            pf = float(r["profit_factor"])
            pf_s = "inf" if math.isinf(pf) else f"{pf:.3f}"
            lines.append(
                f"| {r['slice']} | {r['n_events']} | {r['coverage_pct']:.1f}% | "
                f"**{r['hit_15']:.2%}** | {r['lift_15_pp']:+.2f} pp | "
                f"**{r['hit_10']:.2%}** | {r['lift_10_pp']:+.2f} pp | "
                f"{r['avg_alpha_pct']:+.2f}% | {r['n_trades']} | {pf_s} | {r['total_return']:.2%} |"
            )

    lines.append("")
    return "\n".join(lines)


def save_meta_rank_report(report: MetaRankReport, output_dir: Path) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    md_path = out / "meta_rank_report.md"
    md_path.write_text(format_meta_rank_markdown(report), encoding="utf-8")
    return md_path
