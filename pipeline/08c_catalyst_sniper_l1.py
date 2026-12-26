"""10:00 Open + Layer 1 (Magnitude/Free-Float/PEAD) + Strict Catalyst Filter + Wide Swing Trail Verification.

100% Local CPU (0 Colab credits, 0 Qwen API at inference), strictly Purged Walk-Forward OOF across 101 BIST tickers.
"""

from __future__ import annotations

import bisect
import importlib
import re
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

_BOILERPLATE_RE = re.compile(
    r"kredi derecelendirme|yönetim kurulu üye|görevden ayrıl|yeni genel müdür|ataması|genel kurul|"
    r"sorumluluk beyanı|yatırımcı ilişkileri|bağımsız denetim|esas sözleşme tadil|adres değişikliği|"
    r"kayıtlı sermaye tavanı geçerlilik|pay alım satım bildirimi|likidite sağlayıcılık",
    re.IGNORECASE,
)

_CATALYST_KW_RE = re.compile(
    r"yeni iş|ihale|sözleşme|sipariş|geri alım programı|bedelsiz|bedelli|kar payı|temettü|"
    r"yatırım teşvik|kapasite artışı|fabrika|devralma|birleşme|satın alma|hisse satışı|"
    r"milyon usd|milyon eur|milyar tl|milyon dolar|milyon euro|rekor|ceza|fesih|iptal|üretim durdur",
    re.IGNORECASE,
)


def _sim_trail(
    g: pd.DataFrame,
    idx: int,
    ep: float,
    max_hold: int,
    hard_stop: float,
    trail_act: float,
    trail_dist: float,
    rt_cost: float = 0.005,
) -> tuple[float, int, float]:
    end_j = min(len(g) - 1, idx + max_hold - 1)
    peak = ep
    exit_p = float(g["close"].iat[end_j])
    hold_d = end_j - idx + 1
    for j in range(idx, end_j + 1):
        hi = float(g["high"].iat[j])
        lo = float(g["low"].iat[j])
        if hi > peak:
            peak = hi
        if (lo - ep) / ep <= hard_stop:
            exit_p = ep * (1.0 + hard_stop)
            hold_d = j - idx + 1
            break
        if (peak - ep) / ep >= trail_act and lo <= peak * (1.0 - trail_dist):
            exit_p = peak * (1.0 - trail_dist)
            hold_d = j - idx + 1
            break
    return (exit_p - ep) / ep - rt_cost, hold_d, (peak - ep) / ep


def _apply_cooldown(df: pd.DataFrame, days: int = 15) -> pd.DataFrame:
    if len(df) == 0:
        return df
    w = df.sort_values("entry_date", kind="mergesort")
    last_d: dict[str, date] = {}
    keep = []
    for r in w.itertuples(index=False):
        tk = str(r.ticker)
        d = r.entry_date if isinstance(r.entry_date, date) else pd.Timestamp(r.entry_date).date()
        if tk not in last_d or (d - last_d[tk]).days >= days:
            keep.append(True)
            last_d[tk] = d
        else:
            keep.append(False)
    return w.loc[keep]


def _fit_blend(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    sc = StandardScaler()
    lr = LogisticRegression(C=0.25, max_iter=300)
    lr.fit(sc.fit_transform(Xtr), ytr)
    p_lr = lr.predict_proba(sc.transform(Xte))[:, 1]
    clf = lgb.LGBMClassifier(
        n_estimators=100, learning_rate=0.03, max_depth=3, num_leaves=7,
        min_child_samples=30, colsample_bytree=0.7, subsample=0.8, subsample_freq=1,
        reg_alpha=1.5, reg_lambda=5.0, random_state=42, verbose=-1,
    )
    clf.fit(Xtr, ytr)
    p_lgb = clf.predict_proba(Xte)[:, 1]
    return (0.5 * p_lr + 0.5 * p_lgb).astype(np.float32)


def run_verification() -> None:
    t0 = time.time()
    m04d = importlib.import_module("pipeline.04d_distill_eval")
    m_kap = importlib.import_module("pipeline.kap_analyzer")
    m08b = importlib.import_module("pipeline.08b_event_hunter_l1_l2")

    daily_map = m08b.build_split_adjusted_daily_and_tape(REPO / "ohlcv.parquet")
    pool_df = pd.read_parquet(REPO / "data" / "processed" / "teacher_pool_local.parquet")
    fund_map = m_kap.load_bist_fundamentals(REPO / "config" / "bist_fundamentals.yaml")

    xu = daily_map["XU100"]
    xu_dates = xu["_d"].tolist()
    xu_close = xu["close"].to_numpy(dtype=np.float64)
    xu_ret5 = xu["pre_ret_5d"].to_numpy(dtype=np.float32)
    xu_ret20 = xu["pre_ret_20d"].to_numpy(dtype=np.float32)
    xu_date_to_idx = {d: i for i, d in enumerate(xu_dates)}

    df = pool_df[pool_df["ticker"].astype(str).isin(daily_map.keys())].copy()
    df["published_at_utc"] = pd.to_datetime(df["published_at_utc"], utc=True)
    df = df.sort_values("published_at_utc", kind="mergesort").reset_index(drop=True)

    # Deterministic KAP features
    kap_dicts = [
        m_kap.analyze_kap_disclosure(
            str(getattr(r, "title", "")),
            str(getattr(r, "body", "")),
            str(getattr(r, "source", "")),
            str(getattr(r, "disclosureClass", "")),
        ).to_feature_dict()
        for r in df.itertuples(index=False)
    ]
    kap_df = pd.DataFrame(kap_dicts, index=df.index)
    for c in kap_df.columns:
        df[c] = kap_df[c].astype(np.float32)

    low_title = df["title"].astype(str).str.lower()
    low_body = df["body"].astype(str).str.lower() if "body" in df.columns else pd.Series("", index=df.index)
    is_new_bb = (
        (low_title.str.contains("geri alım programı", na=False) | low_body.str.contains("geri alım programının başlatıl", na=False) | low_body.str.contains("yeni bir pay geri alım", na=False))
        & (~low_title.str.contains("tarihli", na=False))
    )
    is_routine_bb = low_title.str.contains("payların geri alınmasına ilişkin", na=False) & (~is_new_bb)
    is_boilerplate = low_title.str.contains(_BOILERPLATE_RE, na=False) | is_routine_bb
    has_cat_kw = low_title.str.contains(_CATALYST_KW_RE, na=False) | low_body.str.slice(0, 600).str.contains(_CATALYST_KW_RE, na=False)

    df["is_new_buyback_program"] = is_new_bb.astype(np.float32)
    df["is_boilerplate"] = is_boilerplate.astype(np.int8)
    df["has_cat_kw"] = has_cat_kw.astype(np.int8)

    ist_ts = pd.DatetimeIndex(df["published_at_utc"]).tz_convert("Europe/Istanbul")
    pub_dates = ist_ts.date
    pub_mins = ist_ts.hour * 60 + ist_ts.minute
    ticker_dates_cache = {tk: g["_d"].tolist() for tk, g in daily_map.items()}

    rows: list[dict[str, Any]] = []
    keep_idx: list[int] = []
    recent_pos: dict[str, list[date]] = {}
    recent_neg: dict[str, list[date]] = {}

    for i, r in enumerate(df.itertuples(index=False)):
        tk = str(r.ticker)
        dates = ticker_dates_cache.get(tk)
        if not dates:
            continue
        pdate, pmin = pub_dates[i], int(pub_mins[i])
        idx = bisect.bisect_left(dates, pdate) if pmin < 9 * 60 + 55 else bisect.bisect_right(dates, pdate)
        if idx >= len(dates) - 2:
            continue

        g = daily_map[tk]
        # 10:00 OPEN ENTRY (proven superior to 10:30 FOMO chase!)
        ep = float(g["open"].iat[idx])
        prev_c = float(g["prev_close"].iat[idx]) if idx > 0 else ep
        if not (np.isfinite(ep) and ep > 0 and np.isfinite(prev_c) and prev_c > 0):
            continue

        open_gap = (ep - prev_c) / prev_c
        is_limit_locked = 1 if open_gap >= 0.095 else 0
        entry_d = dates[idx]
        end_idx = min(len(dates) - 1, idx + 9)  # 10 trading days
        end_d = dates[end_idx]

        # Layer 1 Historical Magnitude / Free-Float Scaling
        finfo = fund_map.get(tk, {})
        mcap_now = float(finfo.get("market_cap_tl", 30e9))
        ff_pct = max(0.05, float(finfo.get("free_float_pct", 0.30)))
        latest_c = max(1e-6, float(g["latest_close"].iat[idx]))
        hist_mcap = max(1e8, mcap_now * (prev_c / latest_c))
        hist_ff_mcap = max(1e7, hist_mcap * ff_pct)

        ev_val_tl = m08b.extract_event_value_tl(str(getattr(r, "title", "")), str(getattr(r, "body", "")), entry_d.year)
        val_to_mcap = min(2.0, ev_val_tl / hist_mcap)
        val_to_ff_mcap = min(5.0, ev_val_tl / hist_ff_mcap)
        buyback_to_ff = val_to_ff_mcap if float(r.is_new_buyback_program) > 0.5 else 0.0
        disc = str(getattr(r, "disclosureClass", ""))
        is_contract = 1.0 if (disc == "YENI_IS" or float(r.kap_contract_rev_pct) > 0) else 0.0
        deal_to_ff = val_to_ff_mcap if is_contract > 0.5 else 0.0
        kap_ff_score = float(r.kap_signal_score) / np.sqrt(ff_pct)

        # Deterministic real-catalyst eligibility (zero look-ahead)
        is_real_catalyst = 1 if (
            (int(r.is_boilerplate) == 0)
            and (
                disc in ("YENI_IS", "SERMAYE", "TEMETTU", "FINANSAL_RAPOR")
                or float(r.is_new_buyback_program) > 0.5
                or val_to_ff_mcap >= 0.005
                or int(r.has_cat_kw) == 1
            )
        ) else 0

        # PEAD 14d backward count
        p_hist = [d for d in recent_pos.get(tk, []) if 0 < (entry_d - d).days <= 14]
        n_hist = [d for d in recent_neg.get(tk, []) if 0 < (entry_d - d).days <= 14]
        if float(r.kap_signal_score) >= 0.4 or float(getattr(r, "zs_fin_diff", 0.0)) >= 0.08:
            recent_pos.setdefault(tk, []).append(entry_d)
        elif float(r.kap_signal_score) <= -0.4 or float(getattr(r, "zs_fin_diff", 0.0)) <= -0.08:
            recent_neg.setdefault(tk, []).append(entry_d)

        # Both exit simulators on identical 10:00 Open entry
        tight_net, tight_d, peak15 = _sim_trail(g, idx, ep, max_hold=15, hard_stop=-0.05, trail_act=0.06, trail_dist=0.04)
        wide_net, wide_d, peak20 = _sim_trail(g, idx, ep, max_hold=20, hard_stop=-0.08, trail_act=0.12, trail_dist=0.06)

        win_hi = float(np.nanmax(g["high"].iloc[idx : end_idx + 1]))
        win_lo = float(np.nanmin(g["low"].iloc[idx : end_idx + 1]))
        ret_10d = (float(g["close"].iat[end_idx]) - ep) / ep
        mfe_10d = (win_hi - ep) / ep
        mae_10d = (win_lo - ep) / ep

        xu_ip = xu_date_to_idx.get(dates[max(0, idx - 1)], -1)
        xu_i1 = xu_date_to_idx.get(end_d, -1)
        if xu_ip >= 0 and xu_i1 >= 0 and xu_close[xu_ip] > 0:
            bench_10d = (xu_close[xu_i1] - xu_close[xu_ip]) / xu_close[xu_ip]
            x_r5, x_r20 = float(xu_ret5[xu_ip]), float(xu_ret20[xu_ip])
        else:
            bench_10d, x_r5, x_r20 = 0.0, 0.0, 0.0

        alpha_10d = ret_10d - bench_10d
        # Label aligned with wider swing rally (+12% MFE, +5% alpha, no -8% stop hit)
        y_rally = 1 if (mfe_10d >= 0.12 and alpha_10d >= 0.05 and mae_10d > -0.08 and not is_limit_locked) else 0
        y_crash = 1 if (ret_10d <= -0.08 and alpha_10d <= -0.05) else 0

        keep_idx.append(i)
        rows.append(
            {
                "entry_date": entry_d,
                "label_end_date": end_d,
                "is_top30": 1 if tk in TOP30_SET else 0,
                "is_limit_locked": is_limit_locked,
                "is_real_catalyst": is_real_catalyst,
                "open_gap": np.float32(open_gap),
                "pre_ret_5d": g["pre_ret_5d"].iat[idx],
                "pre_ret_10d": g["pre_ret_10d"].iat[idx],
                "pre_ret_20d": g["pre_ret_20d"].iat[idx],
                "pre_atr14_pct": g["pre_atr14_pct"].iat[idx],
                "pre_dist_hi20": g["pre_dist_hi20"].iat[idx],
                "pre_vol_ratio": g["pre_vol_ratio"].iat[idx],
                "xu_pre_ret_5d": np.float32(x_r5),
                "xu_pre_ret_20d": np.float32(x_r20),
                "log_hist_mcap": np.float32(np.log10(hist_mcap)),
                "log_hist_ff_mcap": np.float32(np.log10(hist_ff_mcap)),
                "free_float_pct": np.float32(ff_pct),
                "val_to_mcap": np.float32(val_to_mcap),
                "val_to_ff_mcap": np.float32(val_to_ff_mcap),
                "buyback_to_ff": np.float32(buyback_to_ff),
                "deal_to_ff": np.float32(deal_to_ff),
                "kap_ff_score": np.float32(kap_ff_score),
                "pead_pos_14d": np.float32(len(p_hist)),
                "pead_neg_14d": np.float32(len(n_hist)),
                "mfe_10d": np.float32(mfe_10d),
                "ret_10d": np.float32(ret_10d),
                "alpha_10d": np.float32(alpha_10d),
                "tight_net": np.float32(tight_net),
                "wide_net": np.float32(wide_net),
                "wide_hold_d": int(wide_d),
                "peak20": np.float32(peak20),
                "y_rally": int(y_rally),
                "y_crash": int(y_crash),
            }
        )

    ev_df = pd.concat([df.iloc[keep_idx].reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    mat_s = pd.to_numeric(ev_df["llm_materiality"], errors="coerce").fillna(0.0) if "llm_materiality" in ev_df.columns else pd.Series(0.0, index=ev_df.index)
    ev_df["_prio"] = 3.0 * ev_df["is_real_catalyst"] + mat_s + 2.0 * ev_df["val_to_ff_mcap"]
    ev_df = ev_df.sort_values(["entry_date", "ticker", "_prio"], ascending=[True, True, False], kind="mergesort")
    ev_df = ev_df.drop_duplicates(subset=["ticker", "entry_date"], keep="first").drop(columns=["_prio"])
    ev_df = ev_df.sort_values("published_at_utc", kind="mergesort").reset_index(drop=True)

    # STRICT CATALYST-ONLY TRAINING & EVALUATION UNIVERSE
    cat_df = ev_df[ev_df["is_real_catalyst"] == 1].reset_index(drop=True)
    cat_emb = m04d._extract_emb_matrix(cat_df)
    print(
        f"[2/4] Strict Real-Catalyst Dataset: {len(cat_df):,} events (filtered from {len(ev_df):,}) | "
        f"Non-TOP30={(cat_df['is_top30']==0).sum():,} | y_rally={cat_df['y_rally'].mean():.1%}, y_crash={cat_df['y_crash'].mean():.1%}",
        flush=True,
    )

    feat_cols = [
        "is_top30", "pre_ret_5d", "pre_ret_10d", "pre_ret_20d", "pre_atr14_pct", "pre_dist_hi20", "pre_vol_ratio", "xu_pre_ret_5d", "xu_pre_ret_20d",
        "kap_is_official", "kap_signal_score", "kap_event_strength", "kap_bedelsiz_pct", "kap_bedelli_pct",
        "kap_contract_rev_pct", "kap_dividend_signal", "kap_buyback_signal", "is_new_buyback_program",
        "zs_fin_pos", "zs_fin_neg", "zs_fin_diff",
        "log_hist_mcap", "log_hist_ff_mcap", "free_float_pct", "val_to_mcap", "val_to_ff_mcap", "buyback_to_ff", "deal_to_ff", "kap_ff_score", "pead_pos_14d", "pead_neg_14d",
    ]
    feat_cols = [c for c in feat_cols if c in cat_df.columns]
    llm_cols = [c for c in m04d.LLM_ALL_COLS if c in cat_df.columns]

    dates_s = pd.to_datetime(cat_df["entry_date"])
    end_dates_s = pd.to_datetime(cat_df["label_end_date"])
    min_d, max_d = dates_s.min(), dates_s.max()

    folds = []
    cur = min_d + pd.DateOffset(months=18)
    while cur < max_d - pd.Timedelta(days=30):
        te_end = min(max_d + pd.Timedelta(days=1), cur + pd.DateOffset(months=6))
        tr_idx = np.flatnonzero((dates_s < cur) & (end_dates_s < cur))
        te_idx = np.flatnonzero((dates_s >= cur) & (dates_s < te_end))
        if len(tr_idx) >= 200 and len(te_idx) >= 30:
            folds.append((len(folds), cur, tr_idx, te_idx))
        cur = cur + pd.DateOffset(months=6)

    print(f"[3/4] Purged WF Catalyst Sniper across {len(folds)} folds (100% Local vs Qwen-14B)...", flush=True)
    oof_chunks: list[pd.DataFrame] = []

    for fid, train_end, tr_idx, te_idx in folds:
        p_ts = pd.to_datetime(pool_df["published_at_utc"], utc=True)
        p_idx = np.flatnonzero((p_ts < pd.Timestamp(train_end, tz="UTC")).to_numpy())
        student = m04d._SixHeadStudent(student_kind="linear").fit(pool_df.iloc[p_idx], m04d._extract_emb_matrix(pool_df.iloc[p_idx]))

        st_tr = student.predict_dict(cat_df.iloc[tr_idx], cat_emb[tr_idx])
        st_te = student.predict_dict(cat_df.iloc[te_idx], cat_emb[te_idx])
        X_st_tr = np.column_stack([st_tr[c] for c in llm_cols]).astype(np.float32)
        X_st_te = np.column_stack([st_te[c] for c in llm_cols]).astype(np.float32)

        Xf_tr = cat_df.iloc[tr_idx][feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        Xf_te = cat_df.iloc[te_idx][feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        Xq_tr = cat_df.iloc[tr_idx][llm_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        Xq_te = cat_df.iloc[te_idx][llm_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)

        fold_out = cat_df.iloc[te_idx][
            ["ticker", "entry_date", "is_top30", "is_limit_locked", "open_gap", "pre_ret_10d", "xu_pre_ret_20d",
             "val_to_ff_mcap", "is_new_buyback_program", "mfe_10d", "ret_10d", "alpha_10d",
             "tight_net", "wide_net", "wide_hold_d", "peak20", "y_rally", "y_crash", "disclosureClass", "title"]
        ].copy()
        fold_out["fold_id"] = fid
        fold_out["st_is_catalyst"] = st_te["llm_is_catalyst"]
        fold_out["st_direction"] = st_te["llm_direction"]

        for tcol, pref in [("y_rally", "rally"), ("y_crash", "crash")]:
            y_tr = cat_df.iloc[tr_idx][tcol].to_numpy(dtype=np.int64)
            lr_emb = LogisticRegression(C=0.2, max_iter=300)
            lr_emb.fit(cat_emb[tr_idx], y_tr)
            ep_tr = lr_emb.predict_proba(cat_emb[tr_idx])[:, 1:2].astype(np.float32)
            ep_te = lr_emb.predict_proba(cat_emb[te_idx])[:, 1:2].astype(np.float32)

            fold_out[f"p_{pref}_local"] = _fit_blend(np.hstack([Xf_tr, X_st_tr, ep_tr]), y_tr, np.hstack([Xf_te, X_st_te, ep_te]))
            fold_out[f"p_{pref}_qwen"] = _fit_blend(np.hstack([Xf_tr, Xq_tr, ep_tr]), y_tr, np.hstack([Xf_te, Xq_te, ep_te]))

        oof_chunks.append(fold_out)

    oof = pd.concat(oof_chunks, ignore_index=True)
    out_dir = REPO / "reports" / "catalyst_sniper_l1"
    out_dir.mkdir(parents=True, exist_ok=True)
    oof.to_csv(out_dir / "catalyst_sniper_l1_oof.csv", index=False, encoding="utf-8")

    print(f"\n[4/4] DONE in {time.time()-t0:.1f}s! ({len(oof):,} strict-catalyst OOF events)", flush=True)

    # Evaluate Tight Trail vs Wide Swing Trail on Non-TOP30 (and with XU100 non-bear gate + unextended pre_ret_10d < 12%)
    base_sub = oof[oof["is_limit_locked"] == 0].copy()
    for model_label, pcol in [("100% LOCAL (L1 Catalyst Sniper)", "p_rally_local"), ("QWEN-14B (L1 Catalyst Sniper)", "p_rally_qwen")]:
        print(f"\n================ {model_label} ================", flush=True)
        for scope_name, mask in [
            ("NON-TOP30 ALL", (base_sub["is_top30"] == 0).to_numpy()),
            ("NON-TOP30 + NO_DRIFT(<12%) + XU_OK(>=-3%)", ((base_sub["is_top30"] == 0) & (base_sub["pre_ret_10d"] < 0.12) & (base_sub["xu_pre_ret_20d"] >= -0.03)).to_numpy()),
        ]:
            s = base_sub.loc[mask]
            auc = roc_auc_score(s["y_rally"], s[pcol]) if s["y_rally"].nunique() == 2 else 0.5
            print(f"  [{scope_name}] (n={len(s):,}, AUC={auc:.3f})", flush=True)
            for q in (0.95, 0.97, 0.98, 0.99):
                thr = float(np.quantile(s[pcol], q))
                top = _apply_cooldown(s[s[pcol] >= thr], days=15)
                if len(top) == 0:
                    continue
                for exit_name, ecol in [("Tight(-5/6-4/15d)", "tight_net"), ("WIDE(-8/12-6/20d)", "wide_net")]:
                    pnl = top[ecol].to_numpy(dtype=np.float64)
                    w, l = pnl[pnl > 0].sum(), abs(pnl[pnl <= 0].sum())
                    pf = w / l if l > 0 else 99.0
                    comp = float(np.prod(1.0 + pnl) - 1.0)
                    print(
                        f"    Top{int(round((1-q)*100)):2d}% (n={len(top):3d}) | {exit_name}: "
                        f"WR={(pnl>0).mean():5.1%} | AvgNet={pnl.mean():+6.2%} | PF={pf:4.2f} | Comp={comp:+6.1%} | "
                        f"Hit>=+12%={(top['peak20']>=0.12).mean():5.1%} | Alpha10d={top['alpha_10d'].mean():+6.2%}",
                        flush=True,
                    )

    # Print Top 15 caught Non-TOP30 Local Catalyst Sniper trades (Wide Trail)
    s_best = base_sub[(base_sub["is_top30"] == 0) & (base_sub["pre_ret_10d"] < 0.12) & (base_sub["xu_pre_ret_20d"] >= -0.03)]
    top15 = _apply_cooldown(s_best.sort_values("p_rally_local", ascending=False).head(50), days=15).sort_values("p_rally_local", ascending=False)
    print("\n=== TOP 15 NON-TOP30 100% LOCAL CATALYST SNIPER TRADES (10:00 OPEN + WIDE SWING TRAIL) ===", flush=True)
    for r in top15.head(15).itertuples(index=False):
        print(
            f"  {r.ticker:5s} | {str(r.entry_date)[:10]} | p={r.p_rally_local:.3f} | "
            f"WideNet={r.wide_net:+6.1%} (Peak20={r.peak20:+6.1%}, {r.wide_hold_d:2d}d) | {r.disclosureClass:14s} | {str(r.title)[:55]}",
            flush=True,
        )


if __name__ == "__main__":
    run_verification()

