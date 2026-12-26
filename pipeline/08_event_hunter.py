"""100-Stock Split-Adjusted Post-News Rally & Crash Event Hunter (`08_event_hunter.py`).

Focuses specifically on rare, high-impact post-news moves (10-day rally >= +10% with >= +5% alpha,
and 10-day crash <= -8% or <= -6% alpha) across the full 100-stock BIST universe (TOP30 + 71 mid-caps).

Zero look-ahead guarantees:
  - Unadjusted BIST stock splits are backward-adjusted per ticker before any return/feature calc.
  - Pre-news technical features strictly use bars ending BEFORE the event trading day (`idx - 1`).
  - Purged Walk-Forward splits purge any training event whose 10-day label window overlaps `test_start`.
  - Runs 100% locally on CPU and compares `Local (BGE-M3 + KAP + Student)` vs `Qwen-14B Teacher`.
"""

from __future__ import annotations

import bisect
import importlib
import sys
import time
from datetime import date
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

TOP30_SET = {
    "AKBNK", "ASELS", "BIMAS", "EREGL", "GARAN", "ISCTR", "KCHOL", "MGROS", "OYAKC", "PETKM",
    "SAHOL", "SISE", "TCELL", "TKFEN", "THYAO", "TTKOM", "TUPRS", "YKBNK", "FROTO", "TOASO",
    "TAVHL", "PGSUS", "ARCLK", "EKGYO", "VAKBN", "HALKB", "ASTOR", "TSKB", "CIMSA", "SASA",
}


def build_split_adjusted_daily(
    ohlcv_path: Path,
    tz_name: str = "Europe/Istanbul",
) -> dict[str, pd.DataFrame]:
    """Load 100-stock 5m OHLCV, aggregate to daily, and backward-adjust unadjusted BIST splits."""
    raw = pd.read_parquet(ohlcv_path)
    tcol = "bar_time" if "bar_time" in raw.columns else "timestamp"
    ts = pd.to_datetime(raw[tcol], errors="coerce")
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(tz_name, ambiguous="NaT", nonexistent="shift_forward")
    ts_ist = ts.dt.tz_convert(tz_name)
    raw = raw.assign(_d=ts_ist.dt.date, _ts_ns=ts_ist.dt.tz_convert("UTC").astype("int64"))
    raw = raw.dropna(subset=["_d"]).sort_values(["ticker", "_ts_ns"], kind="mergesort")

    daily = (
        raw.groupby(["ticker", "_d"], sort=True, as_index=False)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
    )

    out: dict[str, pd.DataFrame] = {}
    splits_fixed = 0
    for tk, grp in daily.groupby("ticker", sort=False):
        g = grp.sort_values("_d").reset_index(drop=True).copy()
        o = g["open"].to_numpy(dtype=np.float64, copy=True)
        h = g["high"].to_numpy(dtype=np.float64, copy=True)
        l = g["low"].to_numpy(dtype=np.float64, copy=True)
        c = g["close"].to_numpy(dtype=np.float64, copy=True)
        v = g["volume"].to_numpy(dtype=np.float64, copy=True)

        # BIST daily floor is -10%; an overnight open/prev_close <= 0.72 is an unadjusted split
        for i in range(1, len(g)):
            if c[i - 1] > 0 and o[i] > 0:
                ratio = o[i] / c[i - 1]
                if ratio <= 0.72:
                    o[:i] *= ratio
                    h[:i] *= ratio
                    l[:i] *= ratio
                    c[:i] *= ratio
                    v[:i] /= ratio
                    splits_fixed += 1

        # Precompute strictly causal daily technicals (shifted by 1 day so row i only sees <= i-1)
        s_c = pd.Series(c)
        s_h = pd.Series(h)
        s_l = pd.Series(l)
        s_v = pd.Series(v)
        prev_c = s_c.shift(1)
        tr = np.maximum(s_h - s_l, np.maximum((s_h - prev_c).abs(), (s_l - prev_c).abs()))
        atr14_pct = (tr.rolling(14, min_periods=5).mean() / s_c).shift(1)
        ret5 = s_c.pct_change(5).shift(1)
        ret20 = s_c.pct_change(20).shift(1)
        hi20 = s_h.rolling(20, min_periods=5).max().shift(1)
        dist_hi20 = (prev_c / hi20) - 1.0
        vol_ratio = (s_v.shift(1) / (s_v.rolling(20, min_periods=5).mean().shift(1) + 1e-6))

        g["open"], g["high"], g["low"], g["close"], g["volume"] = o, h, l, c, v
        g["prev_close"] = prev_c.to_numpy(dtype=np.float64)
        g["pre_ret_5d"] = ret5.fillna(0.0).to_numpy(dtype=np.float32)
        g["pre_ret_20d"] = ret20.fillna(0.0).to_numpy(dtype=np.float32)
        g["pre_atr14_pct"] = atr14_pct.fillna(0.025).to_numpy(dtype=np.float32)
        g["pre_dist_hi20"] = dist_hi20.fillna(0.0).to_numpy(dtype=np.float32)
        g["pre_vol_ratio"] = np.clip(vol_ratio.fillna(1.0).to_numpy(dtype=np.float32), 0.0, 20.0)
        out[str(tk)] = g

    print(f"[1/4] Split-adjusted daily OHLCV ready: {len(out)} tickers | {splits_fixed} splits fixed.", flush=True)
    return out


def build_event_dataset(
    pool_df: pd.DataFrame,
    daily_map: dict[str, pd.DataFrame],
    horizon_days: int = 10,
    rally_mfe_pct: float = 0.10,
    rally_alpha_pct: float = 0.05,
    rally_max_mae: float = -0.05,
    crash_mae_pct: float = -0.08,
    crash_alpha_pct: float = -0.06,
    tz_name: str = "Europe/Istanbul",
) -> pd.DataFrame:
    """Align 16k+ ticker news to split-adjusted 100-stock daily bars & compute 10d Rally/Crash labels."""
    xu = daily_map.get("XU100")
    xu_dates = xu["_d"].tolist() if xu is not None else []
    xu_close = xu["close"].to_numpy(dtype=np.float64) if xu is not None else np.array([])
    xu_ret5 = xu["pre_ret_5d"].to_numpy(dtype=np.float32) if xu is not None else np.array([])
    xu_ret20 = xu["pre_ret_20d"].to_numpy(dtype=np.float32) if xu is not None else np.array([])
    xu_date_to_idx = {d: i for i, d in enumerate(xu_dates)}

    df = pool_df[pool_df["ticker"].astype(str).isin(daily_map.keys())].copy()
    df["published_at_utc"] = pd.to_datetime(df["published_at_utc"], utc=True)
    df = df.sort_values("published_at_utc", kind="mergesort").reset_index(drop=True)

    # Map each news timestamp to its realistic next trading day entry (if after 17:30 IST -> next trading day; else same day if before 10:00, else next trading day for clean daily alignment)
    ist_ts = pd.DatetimeIndex(df["published_at_utc"]).tz_convert(tz_name)
    pub_dates = ist_ts.date
    pub_mins = ist_ts.hour * 60 + ist_ts.minute

    ticker_dates_cache = {tk: g["_d"].tolist() for tk, g in daily_map.items()}
    rows: list[dict[str, Any]] = []
    keep_idx: list[int] = []

    for i, (tk, pdate, pmin) in enumerate(zip(df["ticker"].astype(str), pub_dates, pub_mins)):
        dates = ticker_dates_cache.get(tk)
        if not dates:
            continue
        # If published before 09:55 IST, entry is today's open (bisect_left); else next trading day's open (bisect_right)
        if pmin < 9 * 60 + 55:
            idx = bisect.bisect_left(dates, pdate)
        else:
            idx = bisect.bisect_right(dates, pdate)
        if idx >= len(dates) - 2:
            continue

        g = daily_map[tk]
        ep = float(g["open"].iat[idx])
        prev_c = float(g["prev_close"].iat[idx]) if idx > 0 else ep
        if not (np.isfinite(ep) and ep > 0 and np.isfinite(prev_c) and prev_c > 0):
            continue

        open_gap = (ep - prev_c) / prev_c
        # Realistic BIST limit-lock filter: cannot fill if already +9.5% ceiling locked at open
        is_limit_locked = 1 if open_gap >= 0.095 else 0

        end_idx = min(len(dates) - 1, idx + horizon_days - 1)
        entry_d = dates[idx]
        end_d = dates[end_idx]

        # Simulate realistic 15-day trailing stop PnL as well
        sim_end = min(len(dates) - 1, idx + 14)
        peak = ep
        t_exit = float(g["close"].iat[sim_end])
        t_hold = sim_end - idx + 1
        t_why = "TIME_15D"
        for j in range(idx, sim_end + 1):
            hi_j = float(g["high"].iat[j])
            lo_j = float(g["low"].iat[j])
            if hi_j > peak:
                peak = hi_j
            if (lo_j - ep) / ep <= -0.05:
                t_exit = ep * 0.95
                t_hold = j - idx + 1
                t_why = "HARD_STOP"
                break
            if (peak - ep) / ep >= 0.06 and lo_j <= peak * 0.96:
                t_exit = peak * 0.96
                t_hold = j - idx + 1
                t_why = "TRAIL_STOP"
                break
        trail_net_ret = (t_exit - ep) / ep - 0.005  # 50 bps RT cost

        # 10-day MFE, MAE, Close Return, and XU100 Alpha
        win_hi = float(np.nanmax(g["high"].iloc[idx : end_idx + 1]))
        win_lo = float(np.nanmin(g["low"].iloc[idx : end_idx + 1]))
        end_c = float(g["close"].iat[end_idx])

        mfe_10d = (win_hi - ep) / ep
        mae_10d = (win_lo - ep) / ep
        ret_10d = (end_c - ep) / ep

        xu_i0 = xu_date_to_idx.get(dates[max(0, idx - 1)], -1)
        xu_i1 = xu_date_to_idx.get(end_d, -1)
        if xu_i0 >= 0 and xu_i1 >= 0 and xu_close[xu_i0] > 0:
            bench_10d = (xu_close[xu_i1] - xu_close[xu_i0]) / xu_close[xu_i0]
            x_r5 = float(xu_ret5[xu_i0])
            x_r20 = float(xu_ret20[xu_i0])
        else:
            bench_10d, x_r5, x_r20 = 0.0, 0.0, 0.0

        alpha_10d = ret_10d - bench_10d
        y_rally = 1 if (mfe_10d >= rally_mfe_pct and alpha_10d >= rally_alpha_pct and mae_10d > rally_max_mae and not is_limit_locked) else 0
        # Strict directional closing crash (NOT high-volatility intraday swing!)
        y_crash = 1 if (ret_10d <= crash_mae_pct and alpha_10d <= crash_alpha_pct) else 0

        keep_idx.append(i)
        rows.append(
            {
                "entry_date": entry_d,
                "label_end_date": end_d,
                "is_top30": 1 if tk in TOP30_SET else 0,
                "is_limit_locked": is_limit_locked,
                "open_gap": np.float32(open_gap),
                "pre_ret_5d": g["pre_ret_5d"].iat[idx],
                "pre_ret_20d": g["pre_ret_20d"].iat[idx],
                "pre_atr14_pct": g["pre_atr14_pct"].iat[idx],
                "pre_dist_hi20": g["pre_dist_hi20"].iat[idx],
                "pre_vol_ratio": g["pre_vol_ratio"].iat[idx],
                "xu_pre_ret_5d": np.float32(x_r5),
                "xu_pre_ret_20d": np.float32(x_r20),
                "mfe_10d": np.float32(mfe_10d),
                "mae_10d": np.float32(mae_10d),
                "ret_10d": np.float32(ret_10d),
                "alpha_10d": np.float32(alpha_10d),
                "trail_net_ret": np.float32(trail_net_ret),
                "trail_hold_d": int(t_hold),
                "trail_why": t_why,
                "y_rally_10d": int(y_rally),
                "y_crash_10d": int(y_crash),
            }
        )

    out = df.iloc[keep_idx].reset_index(drop=True)
    meta_df = pd.DataFrame(rows)
    out = pd.concat([out, meta_df], axis=1)
    # Deduplicate same (ticker, entry_date) keeping highest materiality / KAP official event
    mat_s = pd.to_numeric(out["llm_materiality"], errors="coerce").fillna(0.0) if "llm_materiality" in out.columns else pd.Series(0.0, index=out.index)
    kap_s = (out["source"].astype(str).str.lower() == "kap").astype(float) if "source" in out.columns else pd.Series(0.0, index=out.index)
    out["_prio"] = mat_s + 0.5 * kap_s
    out = out.sort_values(["entry_date", "ticker", "_prio"], ascending=[True, True, False], kind="mergesort")
    out = out.drop_duplicates(subset=["ticker", "entry_date"], keep="first").drop(columns=["_prio"])
    out = out.sort_values("published_at_utc", kind="mergesort").reset_index(drop=True)
    print(
        f"[2/4] Built 100-stock event dataset: {len(out):,} unique (ticker,day) events | "
        f"TOP30={out['is_top30'].sum():,}, Non-TOP30={(out['is_top30']==0).sum():,} | "
        f"y_rally_10d={out['y_rally_10d'].mean():.1%}, y_crash_10d={out['y_crash_10d'].mean():.1%}",
        flush=True,
    )
    return out


def _apply_ticker_cooldown(df: pd.DataFrame, cooldown_days: int = 15) -> pd.DataFrame:
    """Keep only non-overlapping signals per ticker separated by at least `cooldown_days` calendar days."""
    if len(df) == 0:
        return df
    work = df.sort_values("entry_date", kind="mergesort")
    last_d: dict[str, date] = {}
    keep_mask = []
    for r in work.itertuples(index=False):
        tk = str(r.ticker)
        d = r.entry_date if isinstance(r.entry_date, date) else pd.Timestamp(r.entry_date).date()
        prev = last_d.get(tk)
        if prev is None or (d - prev).days >= cooldown_days:
            keep_mask.append(True)
            last_d[tk] = d
        else:
            keep_mask.append(False)
    return work.loc[keep_mask]


def _eval_top_k(df_oof: pd.DataFrame, score_col: str, label: str, is_crash: bool = False) -> None:
    sub = df_oof[(df_oof["is_limit_locked"] == 0) & (df_oof["is_routine_daily_buyback"] == 0)].copy() if not is_crash else df_oof.copy()
    target = "y_crash_10d" if is_crash else "y_rally_10d"
    auc = roc_auc_score(sub[target], sub[score_col])
    print(f"\n=== {label} (n={len(sub):,}, OOF ROC-AUC={auc:.4f}) ===", flush=True)

    for scope_name, mask in [
        ("ALL 100", np.ones(len(sub), dtype=bool)),
        ("TOP30", (sub["is_top30"] == 1).to_numpy()),
        ("NON-TOP30 (71 Mid-Cap)", (sub["is_top30"] == 0).to_numpy()),
    ]:
        s = sub.loc[mask]
        if len(s) < 50:
            continue
        s_auc = roc_auc_score(s[target], s[score_col]) if s[target].nunique() == 2 else 0.5
        parts = [f"AUC={s_auc:.3f}"]
        for q in (0.95, 0.98, 0.99):
            thr = float(np.quantile(s[score_col], q))
            top = _apply_ticker_cooldown(s[s[score_col] >= thr], cooldown_days=15)
            if len(top) == 0:
                continue
            if not is_crash:
                pnl = top["trail_net_ret"].to_numpy(dtype=np.float64)
                w = pnl[pnl > 0].sum()
                l = abs(pnl[pnl <= 0].sum())
                pf = w / l if l > 0 else 99.0
                parts.append(
                    f"Top{int(round((1-q)*100))}% (n={len(top)}): Hit10%={top['y_rally_10d'].mean():.1%} "
                    f"WR={(pnl>0).mean():.1%} AvgNet={pnl.mean():+.2%} Alpha10d={top['alpha_10d'].mean():+.2%} PF={pf:.2f}"
                )
            else:
                parts.append(
                    f"Top{int(round((1-q)*100))}% (n={len(top)}): CrashRate={top['y_crash_10d'].mean():.1%} "
                    f"Avg10d={top['ret_10d'].mean():+.2%} Alpha10d={top['alpha_10d'].mean():+.2%}"
                )
        print(f"  [{scope_name:22s}] " + " | ".join(parts), flush=True)


def run_event_hunter() -> None:
    t0 = time.time()
    m04d = importlib.import_module("pipeline.04d_distill_eval")

    daily_map = build_split_adjusted_daily(REPO / "ohlcv.parquet")
    pool_df = pd.read_parquet(REPO / "data" / "processed" / "teacher_pool_local.parquet")

    ev_df = build_event_dataset(pool_df, daily_map)
    # Attach deterministic KAP analyzer features (buyback, contract rev%, bedelsiz, bedelli, SPK, etc.)
    m_kap = importlib.import_module("pipeline.kap_analyzer")
    kap_dicts = [
        m_kap.analyze_kap_disclosure(
            str(getattr(r, "title", "")),
            str(getattr(r, "body", "")),
            str(getattr(r, "source", "")),
            str(getattr(r, "disclosureClass", "")),
        ).to_feature_dict()
        for r in ev_df.itertuples(index=False)
    ]
    kap_feat_df = pd.DataFrame(kap_dicts, index=ev_df.index)
    for c in kap_feat_df.columns:
        ev_df[c] = kap_feat_df[c].astype(np.float32)

    # Distinguish NEW buyback program launch (explosive!) vs routine daily buyback execution
    low_title = ev_df["title"].astype(str).str.lower()
    low_body = ev_df["body"].astype(str).str.lower() if "body" in ev_df.columns else pd.Series("", index=ev_df.index)
    is_new_bb = (
        (low_title.str.contains("geri alım programı", na=False) | low_body.str.contains("geri alım programının başlatıl", na=False) | low_body.str.contains("yeni bir pay geri alım", na=False))
        & (~low_title.str.contains("tarihli", na=False))
    )
    is_routine_bb = (
        low_title.str.contains("payların geri alınmasına ilişkin", na=False)
        & (~is_new_bb)
    )
    ev_df["is_new_buyback_program"] = is_new_bb.astype(np.float32)
    ev_df["is_routine_daily_buyback"] = is_routine_bb.astype(np.float32)

    ev_emb = m04d._extract_emb_matrix(ev_df)

    # Tabular feature sets
    tech_cols = ["is_top30", "pre_ret_5d", "pre_ret_20d", "pre_atr14_pct", "pre_dist_hi20", "pre_vol_ratio", "xu_pre_ret_5d", "xu_pre_ret_20d"]
    kap_cols = [c for c in ("kap_is_official", "kap_signal_score", "kap_event_strength", "kap_bedelsiz_pct", "kap_bedelli_pct", "kap_has_spk_approved", "kap_has_new_contract", "kap_contract_rev_pct", "kap_has_dividend", "kap_has_buyback", "is_new_buyback_program", "is_routine_daily_buyback", "zs_fin_pos", "zs_fin_neg", "zs_fin_diff") if c in ev_df.columns]
    llm_cols = [c for c in m04d.LLM_ALL_COLS if c in ev_df.columns]

    # Purged Walk-Forward splits (18m train -> 10 trading day purge -> 6m test)
    dates_s = pd.to_datetime(ev_df["entry_date"])
    end_dates_s = pd.to_datetime(ev_df["label_end_date"])
    min_d, max_d = dates_s.min(), dates_s.max()

    folds = []
    cur = min_d + pd.DateOffset(months=18)
    while cur < max_d - pd.Timedelta(days=30):
        te_end = min(max_d + pd.Timedelta(days=1), cur + pd.DateOffset(months=6))
        tr_idx = np.flatnonzero((dates_s < cur) & (end_dates_s < cur))
        te_idx = np.flatnonzero((dates_s >= cur) & (dates_s < te_end))
        if len(tr_idx) >= 300 and len(te_idx) >= 50:
            folds.append((len(folds), cur, tr_idx, te_idx))
        cur = cur + pd.DateOffset(months=6)

    print(f"[3/4] Running Purged Walk-Forward Event Hunter across {len(folds)} folds...", flush=True)
    oof_chunks: list[pd.DataFrame] = []

    for fid, train_end, tr_idx, te_idx in folds:
        # 1. Fit causal Local Linear Student on all ticker news <= train_end
        p_ts = pd.to_datetime(pool_df["published_at_utc"], utc=True)
        p_idx = np.flatnonzero((p_ts < pd.Timestamp(train_end, tz="UTC")).to_numpy())
        pool_emb_sub = m04d._extract_emb_matrix(pool_df.iloc[p_idx])
        student = m04d._SixHeadStudent(student_kind="linear").fit(pool_df.iloc[p_idx], pool_emb_sub)

        st_tr = student.predict_dict(ev_df.iloc[tr_idx], ev_emb[tr_idx])
        st_te = student.predict_dict(ev_df.iloc[te_idx], ev_emb[te_idx])
        X_st_tr = np.column_stack([st_tr[c] for c in llm_cols]).astype(np.float32)
        X_st_te = np.column_stack([st_te[c] for c in llm_cols]).astype(np.float32)

        X_base_tr = ev_df.iloc[tr_idx][tech_cols + kap_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        X_base_te = ev_df.iloc[te_idx][tech_cols + kap_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)

        X_qwen_tr = ev_df.iloc[tr_idx][llm_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        X_qwen_te = ev_df.iloc[te_idx][llm_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)

        fold_out = ev_df.iloc[te_idx][
            ["ticker", "entry_date", "is_top30", "is_limit_locked", "is_routine_daily_buyback", "is_new_buyback_program", "open_gap", "mfe_10d", "mae_10d", "ret_10d", "alpha_10d", "trail_net_ret", "trail_hold_d", "trail_why", "y_rally_10d", "y_crash_10d", "disclosureClass", "title"] + llm_cols
        ].copy()
        fold_out["fold_id"] = fid

        for target_col, prefix in [("y_rally_10d", "rally"), ("y_crash_10d", "crash")]:
            y_tr = ev_df.iloc[tr_idx][target_col].to_numpy(dtype=np.int64)

            # Direct embedding L2 LogReg text score (fit strictly on train fold)
            lr_emb = LogisticRegression(C=0.2, max_iter=300)
            lr_emb.fit(ev_emb[tr_idx], y_tr)
            emb_p_tr = lr_emb.predict_proba(ev_emb[tr_idx])[:, 1:2].astype(np.float32)
            emb_p_te = lr_emb.predict_proba(ev_emb[te_idx])[:, 1:2].astype(np.float32)

            X_local_tr = np.hstack([X_base_tr, X_st_tr, emb_p_tr])
            X_local_te = np.hstack([X_base_te, X_st_te, emb_p_te])
            X_teach_tr = np.hstack([X_base_tr, X_qwen_tr, emb_p_tr])
            X_teach_te = np.hstack([X_base_te, X_qwen_te, emb_p_te])

            for mode_name, Xtr, Xte in [("local", X_local_tr, X_local_te), ("qwen", X_teach_tr, X_teach_te)]:
                sc = StandardScaler()
                lr = LogisticRegression(C=0.25, max_iter=300)
                lr.fit(sc.fit_transform(Xtr), y_tr)
                p_lr = lr.predict_proba(sc.transform(Xte))[:, 1]

                clf = lgb.LGBMClassifier(
                    n_estimators=100, learning_rate=0.03, max_depth=3, num_leaves=7,
                    min_child_samples=40, colsample_bytree=0.7, subsample=0.8, subsample_freq=1,
                    reg_alpha=1.5, reg_lambda=5.0, random_state=42, verbose=-1,
                )
                clf.fit(Xtr, y_tr)
                p_lgb = clf.predict_proba(Xte)[:, 1]
                fold_out[f"p_{prefix}_{mode_name}"] = (0.5 * p_lr + 0.5 * p_lgb).astype(np.float32)

        oof_chunks.append(fold_out)

    oof = pd.concat(oof_chunks, ignore_index=True)
    out_dir = REPO / "reports" / "event_hunter_100"
    out_dir.mkdir(parents=True, exist_ok=True)
    oof_csv = out_dir / "event_hunter_100_oof.csv"
    oof.to_csv(oof_csv, index=False, encoding="utf-8")

    print(f"\n[4/4] DONE in {time.time()-t0:.1f}s! Saved {len(oof):,} OOF events -> {oof_csv}", flush=True)
    _eval_top_k(oof, "p_rally_local", "10D RALLY HUNTER — 100% LOCAL (BGE-M3 + KAP + Student)", is_crash=False)
    _eval_top_k(oof, "p_rally_qwen",  "10D RALLY HUNTER — QWEN-14B TEACHER", is_crash=False)
    _eval_top_k(oof, "p_crash_local", "10D CRASH HUNTER — 100% LOCAL (BGE-M3 + KAP + Student)", is_crash=True)
    _eval_top_k(oof, "p_crash_qwen",  "10D CRASH HUNTER — QWEN-14B TEACHER", is_crash=True)

    # Also print Top 15 unique (cooldown-filtered) Non-TOP30 rallies & crashes!
    non30 = oof[(oof["is_top30"] == 0) & (oof["is_limit_locked"] == 0) & (oof["is_routine_daily_buyback"] == 0)]
    non30_top = _apply_ticker_cooldown(non30.sort_values("p_rally_local", ascending=False).head(60), cooldown_days=15).sort_values("p_rally_local", ascending=False)
    print("\n=== TOP 12 UNIQUE NON-TOP30 RALLY SIGNALS (100% LOCAL OOF, 15d Cooldown) ===", flush=True)
    for r in non30_top.head(12).itertuples(index=False):
        print(
            f"  {r.ticker:5s} | {str(r.entry_date)[:10]} | p={r.p_rally_local:.3f} | "
            f"Net={r.trail_net_ret:+.1%} (MFE10d={r.mfe_10d:+.1%}, Alpha={r.alpha_10d:+.1%}) | {str(r.title)[:65]}",
            flush=True,
        )
    crash_top = _apply_ticker_cooldown(oof.sort_values("p_crash_local", ascending=False).head(60), cooldown_days=15).sort_values("p_crash_local", ascending=False)
    print("\n=== TOP 12 UNIQUE DIRECTIONAL CRASH SIGNALS (100% LOCAL OOF, 15d Cooldown) ===", flush=True)
    for r in crash_top.head(12).itertuples(index=False):
        print(
            f"  {r.ticker:5s} | {str(r.entry_date)[:10]} | p={r.p_crash_local:.3f} | "
            f"Ret10d={r.ret_10d:+.1%} (Alpha={r.alpha_10d:+.1%}) | {str(r.title)[:65]}",
            flush=True,
        )


if __name__ == "__main__":
    run_event_hunter()
