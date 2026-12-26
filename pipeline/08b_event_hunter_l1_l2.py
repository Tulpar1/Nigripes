"""Layer 1 (Magnitude / Free-Float Scaling) + Layer 2 (5m Post-News Tape Confirmation) Event Hunter.

Runs 100% locally on CPU (0 Colab credits, 0 external API) across all 101 BIST tickers (`9.98M` 5m bars).

Zero look-ahead guarantees:
  - Unadjusted BIST splits are backward-adjusted per ticker on BOTH daily and 5m opening-30m bars.
  - Historical market cap on day t-1 is reconstructed via split-adjusted price scaling (`mcap_now * close_{t-1} / close_now`).
  - Layer 2 Tape Confirmation uses ONLY the 10:00-10:30 IST 5m bars; entry price is strictly `close_1030`
    (with limit-lock >= +9.5% filtered out) and all forward 10d/15d outcomes start AFTER 10:30 IST.
  - Purged Walk-Forward purges any training event whose 10d label window overlaps `test_start`.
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

# Approximate historical yearly USD/TRY & EUR/TRY rates (prevents 2022-2026 currency distortion)
_YEAR_USD_TRY = {2022: 16.6, 2023: 23.8, 2024: 32.8, 2025: 38.5, 2026: 43.0}
_YEAR_EUR_TRY = {2022: 17.5, 2023: 25.7, 2024: 35.5, 2025: 41.5, 2026: 46.5}

_MONEY_RE = re.compile(
    r"(\d{1,4}(?:[.,]\d{1,3})?)\s*(milyon|mn|milyar|bn)\s*(abd doları|usd|dolar|eur|euro|avro|tl|try|türk lirası)",
    re.IGNORECASE,
)


def _parse_num(s: str) -> float:
    s = s.strip()
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".")
    elif "," in s:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return 0.0


def extract_event_value_tl(title: str, body: str, year: int) -> float:
    """Extract largest monetary amount (contracts, buybacks, incentives) in historical TRY."""
    txt = f"{title} {body[:1200]}".lower()
    usd = _YEAR_USD_TRY.get(year, 35.0)
    eur = _YEAR_EUR_TRY.get(year, 38.0)
    best = 0.0
    for m in _MONEY_RE.finditer(txt):
        val = _parse_num(m.group(1))
        if val <= 0:
            continue
        scale = 1e9 if m.group(2).lower() in ("milyar", "bn") else 1e6
        ccy = m.group(3).lower()
        fx = usd if ccy in ("abd doları", "usd", "dolar") else (eur if ccy in ("eur", "euro", "avro") else 1.0)
        tl = val * scale * fx
        if tl > best and tl <= 5e12:
            best = tl
    return best


def build_split_adjusted_daily_and_tape(
    ohlcv_path: Path,
    tz_name: str = "Europe/Istanbul",
) -> dict[str, pd.DataFrame]:
    """Aggregate 9.98M 5m bars into split-adjusted daily OHLCV + 10:00-10:30 Tape Confirmation stats."""
    raw = pd.read_parquet(ohlcv_path)
    tcol = "bar_time" if "bar_time" in raw.columns else "timestamp"
    ts = pd.to_datetime(raw[tcol], errors="coerce")
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(tz_name, ambiguous="NaT", nonexistent="shift_forward")
    ts_ist = ts.dt.tz_convert(tz_name)

    mins = (ts_ist.dt.hour * 60 + ts_ist.dt.minute).to_numpy(dtype=np.int32)
    raw = raw.assign(
        _d=ts_ist.dt.date,
        _ts_ns=ts_ist.dt.tz_convert("UTC").astype("int64"),
        _mins=mins,
    ).dropna(subset=["_d"])
    raw = raw.sort_values(["ticker", "_ts_ns"], kind="mergesort")

    # Full-day OHLCV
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

    # First 30 minutes tape window: 10:00 <= bar_time < 10:30 (bars 10:00, 10:05, 10:10, 10:15, 10:20, 10:25)
    t30 = raw[(raw["_mins"] >= 600) & (raw["_mins"] < 630)]
    tape30 = (
        t30.groupby(["ticker", "_d"], sort=True, as_index=False)
        .agg(
            t30_open=("open", "first"),
            t30_high=("high", "max"),
            t30_low=("low", "min"),
            t30_close=("close", "last"),
            t30_vol=("volume", "sum"),
        )
    )

    # Post-10:30 intraday high/low (for strictly causal post-entry MFE/MAE on entry day!)
    post30 = raw[raw["_mins"] >= 630]
    post30_agg = (
        post30.groupby(["ticker", "_d"], sort=True, as_index=False)
        .agg(
            post30_high=("high", "max"),
            post30_low=("low", "min"),
        )
    )

    merged = daily.merge(tape30, on=["ticker", "_d"], how="left").merge(post30_agg, on=["ticker", "_d"], how="left")

    out: dict[str, pd.DataFrame] = {}
    splits_fixed = 0
    for tk, grp in merged.groupby("ticker", sort=False):
        g = grp.sort_values("_d").reset_index(drop=True).copy()
        p_cols = ["open", "high", "low", "close", "t30_open", "t30_high", "t30_low", "t30_close", "post30_high", "post30_low"]
        arrs = {c: g[c].to_numpy(dtype=np.float64, copy=True) for c in p_cols}
        v_day = g["volume"].to_numpy(dtype=np.float64, copy=True)
        v_30 = g["t30_vol"].fillna(0.0).to_numpy(dtype=np.float64, copy=True)

        # Fill missing tape/post30 with daily open/close fallback
        for c in ("t30_open", "t30_high", "t30_low", "t30_close"):
            m = ~np.isfinite(arrs[c])
            arrs[c][m] = arrs["open"][m]
        for c, fb in (("post30_high", "high"), ("post30_low", "low")):
            m = ~np.isfinite(arrs[c])
            arrs[c][m] = arrs[fb][m]

        # Backward-adjust unadjusted BIST splits (open/prev_close <= 0.72)
        c_arr = arrs["close"]
        o_arr = arrs["open"]
        for i in range(1, len(g)):
            if c_arr[i - 1] > 0 and o_arr[i] > 0:
                ratio = o_arr[i] / c_arr[i - 1]
                if ratio <= 0.72:
                    for col in p_cols:
                        arrs[col][:i] *= ratio
                    v_day[:i] /= ratio
                    v_30[:i] /= ratio
                    splits_fixed += 1

        for col in p_cols:
            g[col] = arrs[col]
        g["volume"] = v_day
        g["t30_vol"] = v_30

        # Strictly causal pre-event daily technicals (shifted by 1 day)
        s_c = pd.Series(arrs["close"])
        s_h = pd.Series(arrs["high"])
        s_l = pd.Series(arrs["low"])
        s_v = pd.Series(v_day)
        s_v30 = pd.Series(v_30)
        prev_c = s_c.shift(1)

        tr = np.maximum(s_h - s_l, np.maximum((s_h - prev_c).abs(), (s_l - prev_c).abs()))
        atr14_pct = (tr.rolling(14, min_periods=5).mean() / s_c).shift(1)
        ret5 = s_c.pct_change(5).shift(1)
        ret10 = s_c.pct_change(10).shift(1)
        ret20 = s_c.pct_change(20).shift(1)
        hi20 = s_h.rolling(20, min_periods=5).max().shift(1)
        dist_hi20 = (prev_c / hi20) - 1.0
        vol_ratio_day = s_v.shift(1) / (s_v.rolling(20, min_periods=5).mean().shift(1) + 1e-6)
        avg20_v30 = s_v30.rolling(20, min_periods=5).mean().shift(1)
        t30_vol_ratio = s_v30 / (avg20_v30 + 1e-6)

        # Tape confirmation metrics (strictly known at 10:30 IST!)
        t30_rng = np.maximum(arrs["t30_high"] - arrs["t30_low"], 1e-8)
        t30_cpos = (arrs["t30_close"] - arrs["t30_low"]) / t30_rng
        t30_ret_from_open = (arrs["t30_close"] - arrs["t30_open"]) / np.maximum(arrs["t30_open"], 1e-8)
        prev_c_np = prev_c.to_numpy(dtype=np.float64)
        t30_ret_from_prev = np.where(prev_c_np > 0, (arrs["t30_close"] - prev_c_np) / prev_c_np, 0.0)
        open_gap = np.where(prev_c_np > 0, (arrs["open"] - prev_c_np) / prev_c_np, 0.0)

        g["prev_close"] = prev_c_np
        g["latest_close"] = float(arrs["close"][-1]) if len(arrs["close"]) else 1.0
        g["pre_ret_5d"] = ret5.fillna(0.0).to_numpy(dtype=np.float32)
        g["pre_ret_10d"] = ret10.fillna(0.0).to_numpy(dtype=np.float32)
        g["pre_ret_20d"] = ret20.fillna(0.0).to_numpy(dtype=np.float32)
        g["pre_atr14_pct"] = atr14_pct.fillna(0.025).to_numpy(dtype=np.float32)
        g["pre_dist_hi20"] = dist_hi20.fillna(0.0).to_numpy(dtype=np.float32)
        g["pre_vol_ratio"] = np.clip(vol_ratio_day.fillna(1.0).to_numpy(dtype=np.float32), 0.0, 20.0)
        g["open_gap"] = np.clip(open_gap, -0.25, 0.25).astype(np.float32)
        g["t30_ret_open"] = np.clip(t30_ret_from_open, -0.20, 0.20).astype(np.float32)
        g["t30_ret_prev"] = np.clip(t30_ret_from_prev, -0.20, 0.20).astype(np.float32)
        g["t30_close_pos"] = np.clip(t30_cpos, 0.0, 1.0).astype(np.float32)
        g["t30_vol_ratio"] = np.clip(t30_vol_ratio.fillna(1.0).to_numpy(dtype=np.float32), 0.0, 30.0)
        out[str(tk)] = g

    print(f"[1/4] Split-adjusted daily + 10:00-10:30 Tape ready: {len(out)} tickers | {splits_fixed} splits fixed.", flush=True)
    return out


def build_l1_l2_dataset(
    pool_df: pd.DataFrame,
    daily_map: dict[str, pd.DataFrame],
    fund_map: dict[str, dict[str, float]],
    horizon_days: int = 10,
    tz_name: str = "Europe/Istanbul",
) -> pd.DataFrame:
    """Build 100-stock dataset with Layer 1 (Historical Magnitude/Free-Float + PEAD) and Layer 2 (10:30 Tape)."""
    m_kap = importlib.import_module("pipeline.kap_analyzer")

    xu = daily_map.get("XU100")
    xu_dates = xu["_d"].tolist() if xu is not None else []
    xu_close = xu["close"].to_numpy(dtype=np.float64) if xu is not None else np.array([])
    xu_t30_ret_prev = xu["t30_ret_prev"].to_numpy(dtype=np.float32) if xu is not None else np.array([])
    xu_ret5 = xu["pre_ret_5d"].to_numpy(dtype=np.float32) if xu is not None else np.array([])
    xu_ret20 = xu["pre_ret_20d"].to_numpy(dtype=np.float32) if xu is not None else np.array([])
    xu_date_to_idx = {d: i for i, d in enumerate(xu_dates)}

    df = pool_df[pool_df["ticker"].astype(str).isin(daily_map.keys())].copy()
    df["published_at_utc"] = pd.to_datetime(df["published_at_utc"], utc=True)
    df = df.sort_values("published_at_utc", kind="mergesort").reset_index(drop=True)

    ist_ts = pd.DatetimeIndex(df["published_at_utc"]).tz_convert(tz_name)
    pub_dates = ist_ts.date
    pub_mins = ist_ts.hour * 60 + ist_ts.minute
    ticker_dates_cache = {tk: g["_d"].tolist() for tk, g in daily_map.items()}

    # Pre-attach deterministic KAP features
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
    df["is_new_buyback_program"] = is_new_bb.astype(np.float32)
    df["is_routine_daily_buyback"] = is_routine_bb.astype(np.float32)

    rows: list[dict[str, Any]] = []
    keep_idx: list[int] = []

    # Track 14-day per-ticker catalyst history strictly backward (PEAD clustering)
    recent_pos_dates: dict[str, list[date]] = {}
    recent_neg_dates: dict[str, list[date]] = {}

    for i, r in enumerate(df.itertuples(index=False)):
        tk = str(r.ticker)
        pdate = pub_dates[i]
        pmin = int(pub_mins[i])
        dates = ticker_dates_cache.get(tk)
        if not dates:
            continue
        idx = bisect.bisect_left(dates, pdate) if pmin < 9 * 60 + 55 else bisect.bisect_right(dates, pdate)
        if idx >= len(dates) - 2:
            continue

        g = daily_map[tk]
        # STRICT NO-LOOKAHEAD ENTRY AT 10:30 IST (after 10:00-10:30 Tape Confirmation!)
        ep = float(g["t30_close"].iat[idx])
        prev_c = float(g["prev_close"].iat[idx]) if idx > 0 else ep
        if not (np.isfinite(ep) and ep > 0 and np.isfinite(prev_c) and prev_c > 0):
            continue

        t30_ret_prev = float(g["t30_ret_prev"].iat[idx])
        open_gap = float(g["open_gap"].iat[idx])
        # Cannot fill if limit-locked at +9.5% at 10:30
        is_limit_locked = 1 if (t30_ret_prev >= 0.095 or open_gap >= 0.095) else 0

        entry_d = dates[idx]
        end_idx = min(len(dates) - 1, idx + horizon_days - 1)
        end_d = dates[end_idx]

        # Layer 1: Historical Market Cap & Free-Float Scaling (using split-adjusted prev_close)
        finfo = fund_map.get(tk, {})
        mcap_now = float(finfo.get("market_cap_tl", 30e9))
        ff_pct = max(0.05, float(finfo.get("free_float_pct", 0.30)))
        latest_c = max(1e-6, float(g["latest_close"].iat[idx]))
        hist_mcap = max(1e8, mcap_now * (prev_c / latest_c))
        hist_ff_mcap = max(1e7, hist_mcap * ff_pct)

        ev_val_tl = extract_event_value_tl(str(getattr(r, "title", "")), str(getattr(r, "body", "")), entry_d.year)
        val_to_mcap = min(2.0, ev_val_tl / hist_mcap)
        val_to_ff_mcap = min(5.0, ev_val_tl / hist_ff_mcap)
        buyback_to_ff = val_to_ff_mcap if float(r.is_new_buyback_program) > 0.5 else 0.0
        is_contract = 1.0 if (str(getattr(r, "disclosureClass", "")) == "YENI_IS" or float(r.kap_contract_rev_pct) > 0) else 0.0
        deal_to_ff = val_to_ff_mcap if is_contract > 0.5 else 0.0
        kap_ff_score = float(r.kap_signal_score) / np.sqrt(ff_pct)

        # PEAD 14-day backward cluster count (strictly prior dates < entry_d)
        p_hist = [d for d in recent_pos_dates.get(tk, []) if 0 < (entry_d - d).days <= 14]
        n_hist = [d for d in recent_neg_dates.get(tk, []) if 0 < (entry_d - d).days <= 14]
        pead_pos_14d = len(p_hist)
        pead_neg_14d = len(n_hist)
        if float(r.kap_signal_score) >= 0.4 or float(getattr(r, "zs_fin_diff", 0.0)) >= 0.08:
            recent_pos_dates.setdefault(tk, []).append(entry_d)
        elif float(r.kap_signal_score) <= -0.4 or float(getattr(r, "zs_fin_diff", 0.0)) <= -0.08:
            recent_neg_dates.setdefault(tk, []).append(entry_d)

        # Layer 2: Strictly post-10:30 realistic 15-day trailing stop PnL
        sim_end = min(len(dates) - 1, idx + 14)
        peak = ep
        t_exit = float(g["close"].iat[sim_end])
        t_hold = sim_end - idx + 1
        for j in range(idx, sim_end + 1):
            hi_j = float(g["post30_high"].iat[j]) if j == idx else float(g["high"].iat[j])
            lo_j = float(g["post30_low"].iat[j]) if j == idx else float(g["low"].iat[j])
            if hi_j > peak:
                peak = hi_j
            if (lo_j - ep) / ep <= -0.05:
                t_exit = ep * 0.95
                t_hold = j - idx + 1
                break
            if (peak - ep) / ep >= 0.06 and lo_j <= peak * 0.96:
                t_exit = peak * 0.96
                t_hold = j - idx + 1
                break
        trail_net_ret = (t_exit - ep) / ep - 0.005

        # Strictly post-10:30 10-day MFE, MAE, Ret, Alpha
        hi_slice = np.concatenate([[float(g["post30_high"].iat[idx])], g["high"].iloc[idx + 1 : end_idx + 1].to_numpy(dtype=np.float64)])
        lo_slice = np.concatenate([[float(g["post30_low"].iat[idx])], g["low"].iloc[idx + 1 : end_idx + 1].to_numpy(dtype=np.float64)])
        mfe_10d = (float(np.nanmax(hi_slice)) - ep) / ep
        mae_10d = (float(np.nanmin(lo_slice)) - ep) / ep
        ret_10d = (float(g["close"].iat[end_idx]) - ep) / ep

        xu_i0 = xu_date_to_idx.get(entry_d, -1)
        xu_ip = xu_date_to_idx.get(dates[max(0, idx - 1)], -1)
        xu_i1 = xu_date_to_idx.get(end_d, -1)
        if xu_i0 >= 0 and xu_i1 >= 0 and xu_ip >= 0 and xu_close[xu_ip] > 0:
            xu_1030_p = xu_close[xu_ip] * (1.0 + float(xu_t30_ret_prev[xu_i0]))
            bench_10d = (xu_close[xu_i1] - xu_1030_p) / max(xu_1030_p, 1e-6)
            tape_vs_xu = t30_ret_prev - float(xu_t30_ret_prev[xu_i0])
            x_r5, x_r20 = float(xu_ret5[xu_ip]), float(xu_ret20[xu_ip])
        else:
            bench_10d, tape_vs_xu, x_r5, x_r20 = 0.0, 0.0, 0.0, 0.0

        alpha_10d = ret_10d - bench_10d
        y_rally = 1 if (mfe_10d >= 0.10 and alpha_10d >= 0.05 and mae_10d > -0.05 and not is_limit_locked) else 0
        y_crash = 1 if (ret_10d <= -0.08 and alpha_10d <= -0.05) else 0

        keep_idx.append(i)
        rows.append(
            {
                "entry_date": entry_d,
                "label_end_date": end_d,
                "is_top30": 1 if tk in TOP30_SET else 0,
                "is_limit_locked": is_limit_locked,
                # Base pre-news tech
                "pre_ret_5d": g["pre_ret_5d"].iat[idx],
                "pre_ret_10d": g["pre_ret_10d"].iat[idx],
                "pre_ret_20d": g["pre_ret_20d"].iat[idx],
                "pre_atr14_pct": g["pre_atr14_pct"].iat[idx],
                "pre_dist_hi20": g["pre_dist_hi20"].iat[idx],
                "pre_vol_ratio": g["pre_vol_ratio"].iat[idx],
                "xu_pre_ret_5d": np.float32(x_r5),
                "xu_pre_ret_20d": np.float32(x_r20),
                # Layer 1: Historical Magnitude & Free-Float + PEAD
                "log_hist_mcap": np.float32(np.log10(hist_mcap)),
                "log_hist_ff_mcap": np.float32(np.log10(hist_ff_mcap)),
                "free_float_pct": np.float32(ff_pct),
                "val_to_mcap": np.float32(val_to_mcap),
                "val_to_ff_mcap": np.float32(val_to_ff_mcap),
                "buyback_to_ff": np.float32(buyback_to_ff),
                "deal_to_ff": np.float32(deal_to_ff),
                "kap_ff_score": np.float32(kap_ff_score),
                "pead_pos_14d": np.float32(pead_pos_14d),
                "pead_neg_14d": np.float32(pead_neg_14d),
                # Layer 2: 10:00-10:30 Post-News Tape Confirmation
                "open_gap": np.float32(open_gap),
                "t30_ret_open": g["t30_ret_open"].iat[idx],
                "t30_ret_prev": np.float32(t30_ret_prev),
                "t30_close_pos": g["t30_close_pos"].iat[idx],
                "t30_vol_ratio": g["t30_vol_ratio"].iat[idx],
                "tape_vs_xu_30m": np.float32(tape_vs_xu),
                "gap_sweet_spot": np.float32(1.0 if (0.01 <= t30_ret_prev <= 0.065) else 0.0),
                "tape_confirmed_buy": np.float32(
                    1.0 if (g["t30_close_pos"].iat[idx] >= 0.65 and g["t30_vol_ratio"].iat[idx] >= 2.0 and t30_ret_prev > 0.005 and g["pre_ret_10d"].iat[idx] < 0.12) else 0.0
                ),
                "tape_sell_the_news": np.float32(
                    1.0 if (open_gap >= 0.015 and g["t30_ret_open"].iat[idx] <= -0.015 and g["t30_close_pos"].iat[idx] <= 0.35) else 0.0
                ),
                # Targets & realistic post-10:30 outcomes
                "mfe_10d": np.float32(mfe_10d),
                "mae_10d": np.float32(mae_10d),
                "ret_10d": np.float32(ret_10d),
                "alpha_10d": np.float32(alpha_10d),
                "trail_net_ret": np.float32(trail_net_ret),
                "trail_hold_d": int(t_hold),
                "y_rally_10d": int(y_rally),
                "y_crash_10d": int(y_crash),
            }
        )

    out = df.iloc[keep_idx].reset_index(drop=True)
    out = pd.concat([out, pd.DataFrame(rows)], axis=1)

    # Deduplicate same (ticker, entry_date) keeping highest materiality / monetary event
    mat_s = pd.to_numeric(out["llm_materiality"], errors="coerce").fillna(0.0) if "llm_materiality" in out.columns else pd.Series(0.0, index=out.index)
    out["_prio"] = mat_s + 2.0 * out["val_to_ff_mcap"] + 0.5 * out["kap_is_official"]
    out = out.sort_values(["entry_date", "ticker", "_prio"], ascending=[True, True, False], kind="mergesort")
    out = out.drop_duplicates(subset=["ticker", "entry_date"], keep="first").drop(columns=["_prio"])
    out = out.sort_values("published_at_utc", kind="mergesort").reset_index(drop=True)
    print(
        f"[2/4] Built L1+L2 dataset: {len(out):,} unique events | "
        f"with_money_val={(out['val_to_ff_mcap']>0).sum():,} | tape_confirmed={(out['tape_confirmed_buy']>0.5).sum():,} | "
        f"sell_the_news={(out['tape_sell_the_news']>0.5).sum():,} | y_rally={out['y_rally_10d'].mean():.1%}, y_crash={out['y_crash_10d'].mean():.1%}",
        flush=True,
    )
    return out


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
        min_child_samples=40, colsample_bytree=0.7, subsample=0.8, subsample_freq=1,
        reg_alpha=1.5, reg_lambda=5.0, random_state=42, verbose=-1,
    )
    clf.fit(Xtr, ytr)
    p_lgb = clf.predict_proba(Xte)[:, 1]
    return (0.5 * p_lr + 0.5 * p_lgb).astype(np.float32)


def _summarize_variant(oof: pd.DataFrame, col: str, name: str, is_crash: bool = False) -> None:
    sub = oof[(oof["is_limit_locked"] == 0) & (oof["is_routine_daily_buyback"] == 0)].copy() if not is_crash else oof.copy()
    target = "y_crash_10d" if is_crash else "y_rally_10d"
    print(f"\n=== {name} (ALL AUC={roc_auc_score(sub[target], sub[col]):.4f}) ===", flush=True)
    for scope, mask in [
        ("ALL 100", np.ones(len(sub), dtype=bool)),
        ("NON-TOP30 (71)", (sub["is_top30"] == 0).to_numpy()),
        ("NON-TOP30 + TAPE_CONF", ((sub["is_top30"] == 0) & (sub["tape_confirmed_buy"] > 0.5)).to_numpy()),
    ]:
        s = sub.loc[mask]
        if len(s) < 25:
            continue
        auc = roc_auc_score(s[target], s[col]) if s[target].nunique() == 2 else 0.5
        if scope.endswith("TAPE_CONF") and not is_crash:
            # Evaluate Top 25% & Top 15% of already tape-confirmed mid-caps
            qs = (0.75, 0.85)
        else:
            qs = (0.95, 0.98, 0.99)
        parts = [f"AUC={auc:.3f}"]
        for q in qs:
            thr = float(np.quantile(s[col], q))
            top = _apply_cooldown(s[s[col] >= thr], days=15)
            if len(top) == 0:
                continue
            if not is_crash:
                pnl = top["trail_net_ret"].to_numpy(dtype=np.float64)
                w, l = pnl[pnl > 0].sum(), abs(pnl[pnl <= 0].sum())
                pf = w / l if l > 0 else 99.0
                parts.append(
                    f"Top{int(round((1-q)*100))}% (n={len(top)}): Hit10%={top['y_rally_10d'].mean():.1%} "
                    f"WR={(pnl>0).mean():.1%} Net={pnl.mean():+.2%} Alpha={top['alpha_10d'].mean():+.2%} PF={pf:.2f}"
                )
            else:
                parts.append(
                    f"Top{int(round((1-q)*100))}% (n={len(top)}): Crash={top['y_crash_10d'].mean():.1%} "
                    f"Ret10d={top['ret_10d'].mean():+.2%} Alpha={top['alpha_10d'].mean():+.2%}"
                )
        print(f"  [{scope:21s}] " + " | ".join(parts), flush=True)


def run_l1_l2_ablation() -> None:
    t0 = time.time()
    m04d = importlib.import_module("pipeline.04d_distill_eval")
    m_kap = importlib.import_module("pipeline.kap_analyzer")

    daily_map = build_split_adjusted_daily_and_tape(REPO / "ohlcv.parquet")
    pool_df = pd.read_parquet(REPO / "data" / "processed" / "teacher_pool_local.parquet")
    fund_map = m_kap.load_bist_fundamentals(REPO / "config" / "bist_fundamentals.yaml")

    ev_df = build_l1_l2_dataset(pool_df, daily_map, fund_map)
    ev_emb = m04d._extract_emb_matrix(ev_df)

    base_cols = [
        "is_top30", "pre_ret_5d", "pre_ret_20d", "pre_atr14_pct", "pre_dist_hi20", "pre_vol_ratio", "xu_pre_ret_5d", "xu_pre_ret_20d",
        "kap_is_official", "kap_signal_score", "kap_event_strength", "kap_bedelsiz_pct", "kap_bedelli_pct",
        "kap_contract_rev_pct", "kap_dividend_signal", "kap_buyback_signal", "is_new_buyback_program", "is_routine_daily_buyback",
        "zs_fin_pos", "zs_fin_neg", "zs_fin_diff",
    ]
    base_cols = [c for c in base_cols if c in ev_df.columns]
    l1_cols = ["log_hist_mcap", "log_hist_ff_mcap", "free_float_pct", "val_to_mcap", "val_to_ff_mcap", "buyback_to_ff", "deal_to_ff", "kap_ff_score", "pead_pos_14d", "pead_neg_14d"]
    l2_cols = ["pre_ret_10d", "open_gap", "t30_ret_open", "t30_ret_prev", "t30_close_pos", "t30_vol_ratio", "tape_vs_xu_30m", "gap_sweet_spot", "tape_confirmed_buy", "tape_sell_the_news"]
    llm_cols = [c for c in m04d.LLM_ALL_COLS if c in ev_df.columns]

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

    print(f"[3/4] Running 4-Way Purged WF Ablation (M0 Base vs +L1 Magnitude vs +L2 Tape vs M3 L1+L2, 100% Local) across {len(folds)} folds...", flush=True)
    oof_chunks: list[pd.DataFrame] = []

    for fid, train_end, tr_idx, te_idx in folds:
        p_ts = pd.to_datetime(pool_df["published_at_utc"], utc=True)
        p_idx = np.flatnonzero((p_ts < pd.Timestamp(train_end, tz="UTC")).to_numpy())
        student = m04d._SixHeadStudent(student_kind="linear").fit(pool_df.iloc[p_idx], m04d._extract_emb_matrix(pool_df.iloc[p_idx]))

        st_tr = student.predict_dict(ev_df.iloc[tr_idx], ev_emb[tr_idx])
        st_te = student.predict_dict(ev_df.iloc[te_idx], ev_emb[te_idx])
        X_st_tr = np.column_stack([st_tr[c] for c in llm_cols]).astype(np.float32)
        X_st_te = np.column_stack([st_te[c] for c in llm_cols]).astype(np.float32)

        def _mat(idx_arr: np.ndarray, cols: list[str]) -> np.ndarray:
            return ev_df.iloc[idx_arr][cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)

        Xb_tr, Xb_te = _mat(tr_idx, base_cols), _mat(te_idx, base_cols)
        X1_tr, X1_te = _mat(tr_idx, l1_cols), _mat(te_idx, l1_cols)
        X2_tr, X2_te = _mat(tr_idx, l2_cols), _mat(te_idx, l2_cols)

        fold_out = ev_df.iloc[te_idx][
            ["ticker", "entry_date", "is_top30", "is_limit_locked", "is_routine_daily_buyback", "is_new_buyback_program",
             "val_to_ff_mcap", "t30_ret_prev", "t30_close_pos", "t30_vol_ratio", "tape_confirmed_buy", "tape_sell_the_news",
             "pre_ret_10d", "mfe_10d", "mae_10d", "ret_10d", "alpha_10d", "trail_net_ret", "y_rally_10d", "y_crash_10d", "disclosureClass", "title"]
        ].copy()
        fold_out["fold_id"] = fid

        for target_col, pref in [("y_rally_10d", "rally"), ("y_crash_10d", "crash")]:
            y_tr = ev_df.iloc[tr_idx][target_col].to_numpy(dtype=np.int64)
            lr_emb = LogisticRegression(C=0.2, max_iter=300)
            lr_emb.fit(ev_emb[tr_idx], y_tr)
            ep_tr = lr_emb.predict_proba(ev_emb[tr_idx])[:, 1:2].astype(np.float32)
            ep_te = lr_emb.predict_proba(ev_emb[te_idx])[:, 1:2].astype(np.float32)

            m0_tr, m0_te = np.hstack([Xb_tr, X_st_tr, ep_tr]), np.hstack([Xb_te, X_st_te, ep_te])
            m1_tr, m1_te = np.hstack([m0_tr, X1_tr]), np.hstack([m0_te, X1_te])
            m2_tr, m2_te = np.hstack([m0_tr, X2_tr]), np.hstack([m0_te, X2_te])
            m3_tr, m3_te = np.hstack([m0_tr, X1_tr, X2_tr]), np.hstack([m0_te, X1_te, X2_te])

            fold_out[f"p_{pref}_m0"] = _fit_blend(m0_tr, y_tr, m0_te)
            fold_out[f"p_{pref}_m1"] = _fit_blend(m1_tr, y_tr, m1_te)
            fold_out[f"p_{pref}_m2"] = _fit_blend(m2_tr, y_tr, m2_te)
            fold_out[f"p_{pref}_m3"] = _fit_blend(m3_tr, y_tr, m3_te)

        oof_chunks.append(fold_out)

    oof = pd.concat(oof_chunks, ignore_index=True)
    out_dir = REPO / "reports" / "event_hunter_l1_l2"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "event_hunter_l1_l2_oof.csv"
    oof.to_csv(out_csv, index=False, encoding="utf-8")

    print(f"\n[4/4] DONE in {time.time()-t0:.1f}s! Saved {len(oof):,} OOF events -> {out_csv}", flush=True)
    for col, title in [
        ("p_rally_m0", "RALLY — M0 BASE (100% Local)"),
        ("p_rally_m1", "RALLY — M1 + LAYER 1 (Magnitude / Free-Float / PEAD)"),
        ("p_rally_m2", "RALLY — M2 + LAYER 2 (10:00-10:30 Tape Confirmation)"),
        ("p_rally_m3", "RALLY — M3 FULL (L1 + L2, 100% Local)"),
    ]:
        _summarize_variant(oof, col, title, is_crash=False)

    for col, title in [
        ("p_crash_m0", "CRASH — M0 BASE (100% Local)"),
        ("p_crash_m3", "CRASH — M3 FULL (L1 + L2, 100% Local)"),
    ]:
        _summarize_variant(oof, col, title, is_crash=True)

    # Show top 12 caught Non-TOP30 Tape-Confirmed L1+L2 Rallies
    tc = oof[(oof["is_top30"] == 0) & (oof["is_limit_locked"] == 0) & (oof["is_routine_daily_buyback"] == 0) & (oof["tape_confirmed_buy"] > 0.5)]
    tc_top = _apply_cooldown(tc.sort_values("p_rally_m3", ascending=False).head(50), days=15).sort_values("p_rally_m3", ascending=False)
    print("\n=== TOP 12 NON-TOP30 TAPE-CONFIRMED L1+L2 RALLY SIGNALS (STRICT 10:30 ENTRY) ===", flush=True)
    for r in tc_top.head(12).itertuples(index=False):
        print(
            f"  {r.ticker:5s} | {str(r.entry_date)[:10]} | p={r.p_rally_m3:.3f} | Vol30={r.t30_vol_ratio:4.1f}x CPos={r.t30_close_pos:.2f} | "
            f"Net={r.trail_net_ret:+.1%} (MFE={r.mfe_10d:+.1%}, Alpha={r.alpha_10d:+.1%}) | {str(r.title)[:58]}",
            flush=True,
        )


if __name__ == "__main__":
    run_l1_l2_ablation()

