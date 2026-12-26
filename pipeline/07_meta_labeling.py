"""Purged Walk-Forward Meta-Labeling for Kaplan TOP29 Trades + 100% Local Nigripes News/KAP Features.

Strictly causal (zero look-ahead):
  - For every Kaplan candidate trade at `entry_ts_utc`, only news with `published_at_utc <= entry_ts_utc`
    within lookback windows (24h / 72h) are aggregated.
  - Walk-Forward splits purge any training trade whose `exit_ts_utc >= test_start_ts` (+ 24h embargo).
  - The 6-head local Linear Student (`_SixHeadStudent`) is refitted per fold ONLY on historical news
    strictly prior to `train_end_ts` (100% local, zero Qwen API dependency at inference).
"""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO = Path(r"C:\Users\User\Desktop\markeet_analyzeer")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _ensure_utc(series: pd.Series, tz_name: str = "Europe/Istanbul") -> pd.Series:
    dt = pd.to_datetime(series, errors="coerce")
    if dt.dt.tz is None:
        dt = dt.dt.tz_localize(tz_name, ambiguous="NaT", nonexistent="shift_forward")
    return dt.dt.tz_convert("UTC").dt.as_unit("ns")


def _aggregate_news_for_trades(
    trades_df: pd.DataFrame,
    ticker_news_df: pd.DataFrame,
    macro_news_df: pd.DataFrame,
    student_preds: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Strictly backward aggregation of ticker news (24h/72h) and TR_MACRO (24h) per trade."""
    n = len(trades_df)
    feats: dict[str, np.ndarray] = {
        "has_news_24h": np.zeros(n, dtype=np.float32),
        "news_cnt_24h": np.zeros(n, dtype=np.float32),
        "news_cnt_72h": np.zeros(n, dtype=np.float32),
        "st_dir_mean_24h": np.zeros(n, dtype=np.float32),
        "st_dir_min_24h": np.zeros(n, dtype=np.float32),
        "st_dir_max_24h": np.zeros(n, dtype=np.float32),
        "st_impact_min_24h": np.zeros(n, dtype=np.float32),
        "st_impact_max_24h": np.zeros(n, dtype=np.float32),
        "st_cat_max_24h": np.zeros(n, dtype=np.float32),
        "st_priced_in_mean_24h": np.zeros(n, dtype=np.float32),
        "st_dir_mean_72h": np.zeros(n, dtype=np.float32),
        "st_impact_min_72h": np.zeros(n, dtype=np.float32),
        "zs_diff_mean_24h": np.zeros(n, dtype=np.float32),
        "zs_diff_min_24h": np.zeros(n, dtype=np.float32),
        "kap_official_cnt_72h": np.zeros(n, dtype=np.float32),
        "kap_signal_min_72h": np.zeros(n, dtype=np.float32),
        "kap_signal_max_72h": np.zeros(n, dtype=np.float32),
        "kap_bedelli_max_72h": np.zeros(n, dtype=np.float32),
        "tr_macro_cnt_24h": np.zeros(n, dtype=np.float32),
        "tr_macro_zs_mean_24h": np.zeros(n, dtype=np.float32),
        "tr_macro_zs_min_24h": np.zeros(n, dtype=np.float32),
    }

    # Index ticker news by symbol sorted by timestamp
    tn = ticker_news_df.copy()
    tn["_st_dir"] = student_preds["llm_direction"]
    tn["_st_imp"] = student_preds["llm_impact_signed"]
    tn["_st_cat"] = student_preds["llm_is_catalyst"]
    tn["_st_pin"] = student_preds["llm_priced_in"]
    tn["_ts_ns"] = pd.DatetimeIndex(tn["published_at_utc"]).asi8

    by_sym: dict[str, dict[str, np.ndarray]] = {}
    for sym, grp in tn.groupby("ticker", sort=False):
        g = grp.sort_values("_ts_ns", kind="mergesort")
        by_sym[str(sym)] = {
            "ts": g["_ts_ns"].to_numpy(dtype=np.int64),
            "dir": g["_st_dir"].to_numpy(dtype=np.float32),
            "imp": g["_st_imp"].to_numpy(dtype=np.float32),
            "cat": g["_st_cat"].to_numpy(dtype=np.float32),
            "pin": g["_st_pin"].to_numpy(dtype=np.float32),
            "zs": pd.to_numeric(g["zs_fin_diff"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            if "zs_fin_diff" in g.columns
            else np.zeros(len(g), dtype=np.float32),
            "kap_off": pd.to_numeric(g["kap_is_official"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            if "kap_is_official" in g.columns
            else np.zeros(len(g), dtype=np.float32),
            "kap_sig": pd.to_numeric(g["kap_signal_score"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            if "kap_signal_score" in g.columns
            else np.zeros(len(g), dtype=np.float32),
            "kap_bed": pd.to_numeric(g["kap_bedelli_pct"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            if "kap_bedelli_pct" in g.columns
            else np.zeros(len(g), dtype=np.float32),
        }

    # Index TR_MACRO sorted by timestamp
    m_ts = pd.DatetimeIndex(macro_news_df["published_at_utc"]).asi8 if len(macro_news_df) else np.array([], dtype=np.int64)
    m_zs = (
        pd.to_numeric(macro_news_df["zs_fin_diff"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        if len(macro_news_df) and "zs_fin_diff" in macro_news_df.columns
        else np.zeros(len(macro_news_df), dtype=np.float32)
    )
    if len(m_ts):
        order = np.argsort(m_ts, kind="mergesort")
        m_ts = m_ts[order]
        m_zs = m_zs[order]

    ns_24h = int(pd.Timedelta(hours=24).value)
    ns_72h = int(pd.Timedelta(hours=72).value)
    entry_ns_arr = pd.DatetimeIndex(trades_df["entry_ts_utc"]).asi8
    syms = trades_df["symbol"].astype(str).tolist()

    for i in range(n):
        t_ns = int(entry_ns_arr[i])
        # Macro 24h backward window: (t_ns - 24h, t_ns]
        if len(m_ts):
            hi_m = int(np.searchsorted(m_ts, t_ns, side="right"))
            lo_m = int(np.searchsorted(m_ts, t_ns - ns_24h, side="left"))
            if hi_m > lo_m:
                sl = m_zs[lo_m:hi_m]
                feats["tr_macro_cnt_24h"][i] = float(hi_m - lo_m)
                feats["tr_macro_zs_mean_24h"][i] = float(np.mean(sl))
                feats["tr_macro_zs_min_24h"][i] = float(np.min(sl))

        sym_data = by_sym.get(syms[i])
        if sym_data is None:
            continue
        ts_arr = sym_data["ts"]
        hi = int(np.searchsorted(ts_arr, t_ns, side="right"))
        lo_72 = int(np.searchsorted(ts_arr, t_ns - ns_72h, side="left"))
        lo_24 = int(np.searchsorted(ts_arr, t_ns - ns_24h, side="left"))

        if hi > lo_72:
            feats["news_cnt_72h"][i] = float(hi - lo_72)
            feats["st_dir_mean_72h"][i] = float(np.mean(sym_data["dir"][lo_72:hi]))
            feats["st_impact_min_72h"][i] = float(np.min(sym_data["imp"][lo_72:hi]))
            feats["kap_official_cnt_72h"][i] = float(np.sum(sym_data["kap_off"][lo_72:hi]))
            feats["kap_signal_min_72h"][i] = float(np.min(sym_data["kap_sig"][lo_72:hi]))
            feats["kap_signal_max_72h"][i] = float(np.max(sym_data["kap_sig"][lo_72:hi]))
            feats["kap_bedelli_max_72h"][i] = float(np.max(sym_data["kap_bed"][lo_72:hi]))

        if hi > lo_24:
            feats["has_news_24h"][i] = 1.0
            feats["news_cnt_24h"][i] = float(hi - lo_24)
            feats["st_dir_mean_24h"][i] = float(np.mean(sym_data["dir"][lo_24:hi]))
            feats["st_dir_min_24h"][i] = float(np.min(sym_data["dir"][lo_24:hi]))
            feats["st_dir_max_24h"][i] = float(np.max(sym_data["dir"][lo_24:hi]))
            feats["st_impact_min_24h"][i] = float(np.min(sym_data["imp"][lo_24:hi]))
            feats["st_impact_max_24h"][i] = float(np.max(sym_data["imp"][lo_24:hi]))
            feats["st_cat_max_24h"][i] = float(np.max(sym_data["cat"][lo_24:hi]))
            feats["st_priced_in_mean_24h"][i] = float(np.mean(sym_data["pin"][lo_24:hi]))
            feats["zs_diff_mean_24h"][i] = float(np.mean(sym_data["zs"][lo_24:hi]))
            feats["zs_diff_min_24h"][i] = float(np.min(sym_data["zs"][lo_24:hi]))

    return pd.DataFrame(feats, index=trades_df.index)


def _build_kaplan_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    num_cols = ["hour_of_entry", "entry_weighted_score", "score_5m", "score_15m", "max_cap_pct"]
    out = pd.DataFrame(index=df.index)
    for c in num_cols:
        out[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype(np.float32)

    for mod in ("DONCHIAN", "CLOSEGAP", "OVERSOLD", "MIDBREAK", "GAPFADE"):
        out[f"mod_{mod}"] = (df["module"].astype(str) == mod).astype(np.float32)
    for rg in ("SuperBull", "BullTrend", "LowVolChop", "MildBearGrind", "DeepBearOscillation"):
        out[f"reg_{rg}"] = (df["regime"].astype(str) == rg).astype(np.float32)
    for tr_col in ("entry_trend", "trend_15m"):
        out[f"{tr_col}_bull"] = (df[tr_col].astype(str) == "Bullish").astype(np.float32)
        out[f"{tr_col}_bear"] = (df[tr_col].astype(str) == "Bearish").astype(np.float32)
    return out


def _fit_predict_meta(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    """50/50 blend of regularized L2 LogReg + shallow regularized LightGBM for low-variance OOF."""
    if len(np.unique(y_tr)) < 2:
        return np.full(len(X_te), float(np.mean(y_tr)), dtype=np.float32)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    lr = LogisticRegression(C=0.25, max_iter=300)
    lr.fit(X_tr_s, y_tr)
    p_lr = lr.predict_proba(X_te_s)[:, 1]

    clf = lgb.LGBMClassifier(
        n_estimators=80,
        learning_rate=0.03,
        max_depth=2,
        num_leaves=4,
        min_child_samples=25,
        colsample_bytree=0.7,
        subsample=0.8,
        subsample_freq=1,
        reg_alpha=1.5,
        reg_lambda=5.0,
        random_state=42,
        verbose=-1,
    )
    clf.fit(X_tr, y_tr)
    p_lgb = clf.predict_proba(X_te)[:, 1]
    return (0.5 * p_lr + 0.5 * p_lgb).astype(np.float32)


def _eval_veto_table(df_oof: pd.DataFrame, prob_col: str, higher_is_better: bool = True) -> dict[str, Any]:
    """Evaluate top-k% filtering on OOF trades."""
    y = df_oof["y_meta_win"].to_numpy()
    pnl = df_oof["pnl_pct"].to_numpy(dtype=np.float64)
    p = df_oof[prob_col].to_numpy(dtype=np.float64)
    hl = df_oof["y_heavy_loss"].to_numpy()

    def _stats(mask: np.ndarray) -> dict[str, float]:
        sub_pnl = pnl[mask]
        wins = sub_pnl[sub_pnl > 0].sum()
        losses = abs(sub_pnl[sub_pnl <= 0].sum())
        pf = float(wins / losses) if losses > 0 else 99.0
        return {
            "n": int(mask.sum()),
            "wr": float(y[mask].mean()) if mask.sum() else 0.0,
            "hl": float(hl[mask].mean()) if mask.sum() else 0.0,
            "avg_pnl": float(sub_pnl.mean()) if mask.sum() else 0.0,
            "sum_pnl": float(sub_pnl.sum()) if mask.sum() else 0.0,
            "pf": pf,
        }

    res: dict[str, Any] = {"all": _stats(np.ones(len(df_oof), dtype=bool))}
    for drop_q in (0.10, 0.15, 0.20):
        if higher_is_better:
            thr = float(np.quantile(p, drop_q))
            keep = p >= thr
        else:
            thr = float(np.quantile(p, 1.0 - drop_q))
            keep = p <= thr
        res[f"drop_{int(drop_q*100)}pct"] = _stats(keep)
    return res


def run_meta_labeling_ablation() -> None:
    t0 = time.time()
    m04d = importlib.import_module("pipeline.04d_distill_eval")
    m00 = importlib.import_module("pipeline.00_normalize")

    trades = pd.read_csv(REPO / "data" / "processed" / "kaplan_trades_5y.csv")
    trades["entry_ts_utc"] = _ensure_utc(trades["entry_ts_ist"])
    trades["exit_ts_utc"] = _ensure_utc(trades["exit_ts_ist"])
    trades = trades.sort_values("entry_ts_utc", kind="mergesort").reset_index(drop=True)

    pool_df = pd.read_parquet(REPO / "data" / "processed" / "teacher_pool_local.parquet")
    pool_df["published_at_utc"] = pd.to_datetime(pool_df["published_at_utc"], utc=True).dt.as_unit("ns")
    pool_emb = m04d._extract_emb_matrix(pool_df)

    # Load TR_MACRO news + zs_fin_diff
    raw_news = pd.read_parquet(REPO / "master_news_2022_plus.parquet")
    emb_df = pd.read_parquet(REPO / "data" / "checkpoints" / "embeddings" / "embeddings.parquet")[["news_id", "zs_fin_diff"]]
    norm_news = m00.validate_news_contract(raw_news, include_global_macro=False)
    macro_news = norm_news[norm_news["scope"].astype(str) == "TR_MACRO"][["news_id", "published_at_utc"]].merge(
        emb_df, on="news_id", how="left"
    )
    macro_news["published_at_utc"] = pd.to_datetime(macro_news["published_at_utc"], utc=True).dt.as_unit("ns")

    print(f"Loaded {len(trades):,} Kaplan trades | {len(pool_df):,} ticker news | {len(macro_news):,} TR_MACRO news ({time.time()-t0:.1f}s)")

    # Chronological Purged Walk-Forward folds: Train 18m -> Purge(exit_ts) + 24h Embargo -> Test 6m (step 6m)
    min_ts = trades["entry_ts_utc"].min()
    max_ts = trades["entry_ts_utc"].max()
    embargo = pd.Timedelta(hours=24)

    fold_defs: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    cur_train_end = min_ts + pd.DateOffset(months=18)
    while cur_train_end < max_ts - pd.Timedelta(days=30):
        test_end = min(max_ts + pd.Timedelta(seconds=1), cur_train_end + pd.DateOffset(months=6))
        fold_defs.append((cur_train_end, test_end))
        cur_train_end = cur_train_end + pd.DateOffset(months=6)

    kaplan_X_all = _build_kaplan_feature_matrix(trades)

    oof_rows: list[pd.DataFrame] = []
    for fid, (train_end, test_end) in enumerate(fold_defs):
        # Strictly causal student fitted ONLY on news <= train_end
        p_mask = (pool_df["published_at_utc"] <= train_end).to_numpy()
        p_idx = np.flatnonzero(p_mask)
        if len(p_idx) < 200:
            continue
        student = m04d._SixHeadStudent(student_kind="linear").fit(pool_df.iloc[p_idx], pool_emb[p_idx])

        # Predict student scores only on news <= test_end (we only need up to test_end)
        rel_mask = (pool_df["published_at_utc"] <= test_end).to_numpy()
        rel_idx = np.flatnonzero(rel_mask)
        rel_news = pool_df.iloc[rel_idx].reset_index(drop=True)
        rel_preds = student.predict_dict(rel_news, pool_emb[rel_idx])

        # Purge train trades whose exit_ts >= train_end (or entry_ts > train_end - embargo)
        tr_mask = (trades["entry_ts_utc"] <= train_end - embargo) & (trades["exit_ts_utc"] < train_end)
        te_mask = (trades["entry_ts_utc"] > train_end) & (trades["entry_ts_utc"] <= test_end)
        tr_idx = np.flatnonzero(tr_mask.to_numpy())
        te_idx = np.flatnonzero(te_mask.to_numpy())
        if len(tr_idx) < 60 or len(te_idx) < 10:
            continue

        # Aggregate news features for tr + te using ONLY causal student for this fold
        sub_idx = np.concatenate([tr_idx, te_idx])
        news_feats = _aggregate_news_for_trades(trades.iloc[sub_idx], rel_news, macro_news, rel_preds)
        X_news_tr = news_feats.iloc[: len(tr_idx)].to_numpy(dtype=np.float32)
        X_news_te = news_feats.iloc[len(tr_idx) :].to_numpy(dtype=np.float32)
        X_kap_tr = kaplan_X_all.iloc[tr_idx].to_numpy(dtype=np.float32)
        X_kap_te = kaplan_X_all.iloc[te_idx].to_numpy(dtype=np.float32)

        # Interaction features: DONCHIAN * negative news, OVERSOLD * negative news
        is_don_tr = (trades.iloc[tr_idx]["module"].astype(str) == "DONCHIAN").to_numpy(dtype=np.float32)[:, None]
        is_don_te = (trades.iloc[te_idx]["module"].astype(str) == "DONCHIAN").to_numpy(dtype=np.float32)[:, None]
        is_ov_tr = (trades.iloc[tr_idx]["module"].astype(str) == "OVERSOLD").to_numpy(dtype=np.float32)[:, None]
        is_ov_te = (trades.iloc[te_idx]["module"].astype(str) == "OVERSOLD").to_numpy(dtype=np.float32)[:, None]
        # dir_min_24h is col 4, imp_min_24h is col 6, kap_sig_min_72h is col 15
        inter_tr = np.hstack([is_don_tr * X_news_tr[:, [4, 6, 15]], is_ov_tr * X_news_tr[:, [4, 6, 15]]])
        inter_te = np.hstack([is_don_te * X_news_te[:, [4, 6, 15]], is_ov_te * X_news_te[:, [4, 6, 15]]])

        X_both_tr = np.hstack([X_kap_tr, X_news_tr, inter_tr])
        X_both_te = np.hstack([X_kap_te, X_news_te, inter_te])

        y_win_tr = trades.iloc[tr_idx]["y_meta_win"].to_numpy(dtype=np.int64)
        y_hl_tr = trades.iloc[tr_idx]["y_heavy_loss"].to_numpy(dtype=np.int64)

        fold_df = trades.iloc[te_idx].copy()
        fold_df["fold_id"] = fid
        fold_df["has_news_24h"] = news_feats.iloc[len(tr_idx) :]["has_news_24h"].to_numpy()
        fold_df["news_cnt_72h"] = news_feats.iloc[len(tr_idx) :]["news_cnt_72h"].to_numpy()

        fold_df["p_win_kaplan"] = _fit_predict_meta(X_kap_tr, y_win_tr, X_kap_te)
        fold_df["p_win_news"] = _fit_predict_meta(X_news_tr, y_win_tr, X_news_te)
        fold_df["p_win_both"] = _fit_predict_meta(X_both_tr, y_win_tr, X_both_te)

        fold_df["p_hl_kaplan"] = _fit_predict_meta(X_kap_tr, y_hl_tr, X_kap_te)
        fold_df["p_hl_news"] = _fit_predict_meta(X_news_tr, y_hl_tr, X_news_te)
        fold_df["p_hl_both"] = _fit_predict_meta(X_both_tr, y_hl_tr, X_both_te)
        oof_rows.append(fold_df)

    oof = pd.concat(oof_rows, ignore_index=True)
    out_dir = REPO / "reports" / "meta_labeling"
    out_dir.mkdir(parents=True, exist_ok=True)
    oof_csv = out_dir / "kaplan_meta_oof.csv"
    oof.to_csv(oof_csv, index=False, encoding="utf-8")

    print(f"\n=== PURGED WALK-FORWARD META-LABELING OOF ({len(oof)} trades across {oof['fold_id'].nunique()} folds, {time.time()-t0:.1f}s) ===")
    print(f"News coverage on OOF trades: 24h={oof['has_news_24h'].mean():.1%} | 72h={(oof['news_cnt_72h'] > 0).mean():.1%}")

    print("\n--- ROC-AUC (Strictly OOF) ---")
    for label, target_col, prefix in [("y_meta_win (Win)", "y_meta_win", "p_win"), ("y_heavy_loss (<=-2%)", "y_heavy_loss", "p_hl")]:
        auc_k = roc_auc_score(oof[target_col], oof[f"{prefix}_kaplan"])
        auc_n = roc_auc_score(oof[target_col], oof[f"{prefix}_news"])
        auc_b = roc_auc_score(oof[target_col], oof[f"{prefix}_both"])
        # Also AUC specifically on trades that HAVE news in 72h
        m72 = oof["news_cnt_72h"] > 0
        auc_n72 = roc_auc_score(oof.loc[m72, target_col], oof.loc[m72, f"{prefix}_news"]) if m72.sum() > 20 else 0.5
        auc_b72 = roc_auc_score(oof.loc[m72, target_col], oof.loc[m72, f"{prefix}_both"]) if m72.sum() > 20 else 0.5
        print(f"  {label:22s} | kaplan_only={auc_k:.4f} | news_only={auc_n:.4f} (72h={auc_n72:.4f}) | kaplan+news={auc_b:.4f} (72h={auc_b72:.4f})")

    print("\n--- OOF VETO IMPACT (Drop Worst 10% / 15% / 20% by Predicted Win Prob) ---")
    for name, col, hib in [
        ("p_win_kaplan", "p_win_kaplan", True),
        ("p_win_news", "p_win_news", True),
        ("p_win_both", "p_win_both", True),
        ("p_hl_both (Drop High Risk)", "p_hl_both", False),
    ]:
        ev = _eval_veto_table(oof, col, higher_is_better=hib)
        b = ev["all"]
        d10 = ev["drop_10pct"]
        d15 = ev["drop_15pct"]
        d20 = ev["drop_20pct"]
        print(
            f"  {name:26s} | ALL: WR={b['wr']:.1%} HL={b['hl']:.1%} Avg={b['avg_pnl']:.2f}% PF={b['pf']:.2f} | "
            f"-10%: WR={d10['wr']:.1%} HL={d10['hl']:.1%} Avg={d10['avg_pnl']:.2f}% PF={d10['pf']:.2f} | "
            f"-15%: WR={d15['wr']:.1%} HL={d15['hl']:.1%} Avg={d15['avg_pnl']:.2f}% PF={d15['pf']:.2f} | "
            f"-20%: WR={d20['wr']:.1%} HL={d20['hl']:.1%} Avg={d20['avg_pnl']:.2f}% PF={d20['pf']:.2f}"
        )

    print(f"\nSaved OOF table -> {oof_csv}")


if __name__ == "__main__":
    run_meta_labeling_ablation()

