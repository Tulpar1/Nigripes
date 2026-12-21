"""Pessimistic BIST ablation backtester with limit-lock filter, same-bar SL priority, and Go/No-Go gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pipeline.config_loader import BacktestConfig


@dataclass
class BacktestMetrics:
    n_signals: int
    n_trades: int
    n_missed_limit_lock: int
    precision: float
    profit_factor: float
    sharpe_ratio: float
    max_drawdown: float
    total_return: float
    fold_profit_factors: dict[int, float]
    roc_auc_up: float = 0.5
    p_up_p90: float = 0.0
    p_up_max: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    tp_rate: float = 0.0
    sl_rate: float = 0.0
    horizon_rate: float = 0.0


_HIGH_IMPACT_KAP_CLASSES = frozenset(
    {"YENI_IS", "FINANSAL_RAPOR", "TEMETTU", "SERMAYE"}
)


@dataclass
class AblationReport:
    results: dict[str, BacktestMetrics]
    gate_passed: bool
    gate_reasons: list[str]
    threshold_sweep: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    rank_decile_sweep: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    precision_feed: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    catalyst_breakdown: dict[str, dict[str, Any]] = field(default_factory=dict)
    llm_catalyst_breakdown: dict[str, dict[str, Any]] = field(default_factory=dict)
    kap_module_breakdown: list[dict[str, Any]] = field(default_factory=list)
    sniper_confluence: list[dict[str, Any]] = field(default_factory=list)
    super_consensus: list[dict[str, Any]] = field(default_factory=list)
    stress_tests: list[dict[str, Any]] = field(default_factory=list)
    sc5_validation: dict[str, Any] = field(default_factory=dict)
    feature_importances: dict[str, list[dict[str, Any]]] = field(default_factory=dict)


def _compute_mfe_hit_flags(
    oof_df: pd.DataFrame,
    ticker_bars: dict[str, dict[str, Any]],
    horizon_bars: int,
    eod_cap_time: str = "17:55",
    tz_name: str = "Europe/Istanbul",
    target_pct: float = 0.010,
    max_adverse_pct: float = 0.025,
) -> np.ndarray:
    """Return float32 binary array (1.0 if stock hits +target_pct MFE before -max_adverse_pct MAE)."""
    n = len(oof_df)
    hits = np.zeros(n, dtype=np.float32)
    if n == 0:
        return hits

    eod_cap_sec = _parse_hhmm_seconds(eod_cap_time)
    entry_ts_series = _ensure_utc_ns(oof_df["entry_ts"])
    tickers = oof_df["ticker"].astype(str).tolist()
    entry_prices = pd.to_numeric(oof_df["entry_price"], errors="coerce").to_numpy(dtype=np.float64)

    for i in range(n):
        ep = float(entry_prices[i])
        if not np.isfinite(ep) or ep <= 0.0:
            continue
        bars = ticker_bars.get(tickers[i])
        if bars is None:
            continue
        ts_val = pd.Timestamp(entry_ts_series.iloc[i])
        ts_ns_val = int(ts_val.as_unit("ns").value)
        ts_arr = bars["ts_ns"]
        pos = int(np.searchsorted(ts_arr, ts_ns_val, side="left"))
        if pos >= len(ts_arr):
            continue
        entry_date = ts_val.tz_convert(tz_name).date()
        local_dates = bars["local_dates"]
        local_sec = bars["local_sec"]
        if local_dates[pos] != entry_date or local_sec[pos] > eod_cap_sec:
            continue

        tp_px = ep * (1.0 + float(target_pct))
        sl_px = ep * (1.0 - float(max_adverse_pct))
        highs = bars["high"]
        lows = bars["low"]
        end_pos = min(len(ts_arr), pos + max(1, int(horizon_bars)))
        for j in range(pos, end_pos):
            if local_dates[j] != entry_date or local_sec[j] > eod_cap_sec:
                break
            hit_sl = float(lows[j]) <= sl_px
            hit_tp = float(highs[j]) >= tp_px
            if hit_sl:
                break
            if hit_tp:
                hits[i] = 1.0
                break
    return hits


def _ensure_utc_ns(series: pd.Series) -> pd.Series:
    if len(series) == 0:
        return pd.Series(
            pd.DatetimeIndex([], tz="UTC").as_unit("ns"),
            index=series.index,
            dtype="datetime64[ns, UTC]",
        )
    return pd.to_datetime(series, utc=True).dt.as_unit("ns")


def _parse_hhmm_seconds(value: str) -> int:
    parts = value.strip().split(":")
    return int(parts[0]) * 3600 + int(parts[1]) * 60


def _compute_profit_factor(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return 0.0
    gains = float(returns[returns > 0.0].sum())
    losses = float(np.abs(returns[returns < 0.0].sum()))
    if losses <= 1e-12:
        return float("inf") if gains > 0.0 else 0.0
    return gains / losses


def _compute_max_drawdown(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return 0.0
    equity = np.cumprod(1.0 + returns)
    peak = np.maximum.accumulate(np.concatenate(([1.0], equity)))[1:]
    drawdowns = (equity / peak) - 1.0
    return float(abs(np.min(drawdowns))) if len(drawdowns) > 0 else 0.0


def _compute_sharpe(returns: np.ndarray) -> float:
    if len(returns) < 2:
        return 0.0
    std = float(np.std(returns, ddof=1))
    if std <= 1e-12:
        return 0.0
    return float(np.mean(returns) / std * math.sqrt(len(returns)))


def build_ticker_bars_index(
    ohlcv_df: pd.DataFrame,
    tz_name: str = "Europe/Istanbul",
) -> dict[str, dict[str, np.ndarray]]:
    """Pre-index OHLCV bars per ticker once so repeated tau sweeps never re-copy/sort 10M rows."""
    if len(ohlcv_df) == 0:
        return {}
    cols_need = ["ticker", "timestamp", "high", "low", "close"]
    if "open" in ohlcv_df.columns:
        cols_need.append("open")
    ohlcv_work = ohlcv_df[cols_need].copy()
    ohlcv_work["timestamp"] = _ensure_utc_ns(ohlcv_work["timestamp"])
    ohlcv_work = ohlcv_work.sort_values(["ticker", "timestamp"], kind="mergesort")

    ticker_bars: dict[str, dict[str, np.ndarray]] = {}
    for ticker, grp in ohlcv_work.groupby("ticker", sort=False):
        ts_ns = grp["timestamp"].astype("int64").to_numpy()
        local_dt = grp["timestamp"].dt.tz_convert(tz_name)
        local_dates = local_dt.dt.date.to_numpy()
        local_sec = (
            local_dt.dt.hour.to_numpy() * 3600
            + local_dt.dt.minute.to_numpy() * 60
            + local_dt.dt.second.to_numpy()
        )
        ticker_bars[str(ticker)] = {
            "ts_ns": ts_ns,
            "local_dates": local_dates,
            "local_sec": local_sec,
            "open": grp["open"].to_numpy(dtype=np.float64) if "open" in grp.columns else grp["close"].to_numpy(dtype=np.float64),
            "high": grp["high"].to_numpy(dtype=np.float64),
            "low": grp["low"].to_numpy(dtype=np.float64),
            "close": grp["close"].to_numpy(dtype=np.float64),
        }
    return ticker_bars


def simulate_head_backtest(
    oof_df: pd.DataFrame,
    ohlcv_df: pd.DataFrame,
    horizon_bars: int,
    cfg: BacktestConfig,
    eod_cap_time: str = "17:55",
    tz_name: str = "Europe/Istanbul",
    ticker_bars: dict[str, dict[str, np.ndarray]] | None = None,
) -> tuple[BacktestMetrics, pd.DataFrame]:
    """Run bar-by-bar pessimistic BIST backtest on OOF walk-forward predictions."""
    trade_cols = [
        "row_idx",
        "fold_id",
        "ticker",
        "side",
        "entry_ts",
        "exit_ts",
        "entry_price",
        "exit_price",
        "status",
        "exit_reason",
        "gross_return",
        "net_return",
    ]
    if len(oof_df) == 0:
        empty_metrics = BacktestMetrics(
            n_signals=0,
            n_trades=0,
            n_missed_limit_lock=0,
            precision=0.0,
            profit_factor=0.0,
            sharpe_ratio=0.0,
            max_drawdown=0.0,
            total_return=0.0,
            fold_profit_factors={},
        )
        return empty_metrics, pd.DataFrame(columns=trade_cols)

    eod_cap_sec = _parse_hhmm_seconds(eod_cap_time)
    if ticker_bars is None:
        ticker_bars = build_ticker_bars_index(ohlcv_df, tz_name=tz_name)

    oof_work = oof_df.copy()
    oof_work["entry_ts"] = _ensure_utc_ns(oof_work["entry_ts"])
    oof_work = oof_work.sort_values("entry_ts", kind="mergesort").reset_index(drop=True)

    round_trip_cost = 2.0 * (float(cfg.one_way_cost_bps) / 10_000.0)
    n_signals = 0
    n_missed_limit_lock = 0
    trade_records: list[dict[str, Any]] = []

    for row in oof_work.itertuples(index=False):
        p_up = float(row.p_up)
        p_down = float(row.p_down)

        side: str | None = None
        if p_up >= float(cfg.min_confidence_tau) and p_up >= p_down:
            side = "long"
        elif cfg.allow_short and p_down >= float(cfg.min_confidence_tau) and p_down > p_up:
            side = "short"

        if side is None:
            continue

        n_signals += 1

        entry_price = float(row.entry_price)
        prev_close = float(row.prev_close) if pd.notna(row.prev_close) else np.nan
        tp_pct = float(row.tp_pct)
        sl_pct = float(row.sl_pct)
        entry_ts = pd.Timestamp(row.entry_ts)
        entry_ts_ns = int(entry_ts.as_unit("ns").value)
        ticker = str(row.ticker)

        # BIST Limit Lock filter
        if not np.isnan(prev_close) and prev_close > 0.0:
            move_from_prev = abs(entry_price - prev_close) / prev_close
            if move_from_prev >= float(cfg.limit_lock_pct):
                n_missed_limit_lock += 1
                trade_records.append(
                    {
                        "row_idx": int(row.row_idx),
                        "fold_id": int(row.fold_id),
                        "ticker": ticker,
                        "side": side,
                        "entry_ts": entry_ts,
                        "exit_ts": pd.NaT,
                        "entry_price": entry_price,
                        "exit_price": np.nan,
                        "status": "missed_fill",
                        "exit_reason": "limit_lock",
                        "gross_return": np.nan,
                        "net_return": np.nan,
                    }
                )
                continue

        bars = ticker_bars.get(ticker)
        if bars is None:
            continue

        ts_ns = bars["ts_ns"]
        # Find entry bar index (first bar >= entry_ts_ns)
        start_pos = int(np.searchsorted(ts_ns, entry_ts_ns, side="left"))
        if start_pos >= len(ts_ns):
            continue

        # Scan starting AT the entry bar (entry_ts is bar open) up to horizon_bars capped at same-day EOD
        entry_local = entry_ts.tz_convert(tz_name)
        entry_date = entry_local.date()

        local_dates = bars["local_dates"]
        local_sec = bars["local_sec"]
        if local_dates[start_pos] != entry_date or local_sec[start_pos] > eod_cap_sec:
            continue

        first_scan = start_pos
        highs = bars["high"]
        lows = bars["low"]
        closes = bars["close"]

        if side == "long":
            tp_price = entry_price * (1.0 + tp_pct)
            sl_price = entry_price * (1.0 - sl_pct)
        else:
            tp_price = entry_price * (1.0 - tp_pct)
            sl_price = entry_price * (1.0 + sl_pct)

        exit_price = entry_price
        exit_ts = entry_ts
        exit_reason = "horizon"

        scanned = 0
        last_valid_idx = start_pos
        for idx in range(first_scan, len(ts_ns)):
            if scanned >= int(horizon_bars):
                break
            if local_dates[idx] != entry_date or local_sec[idx] > eod_cap_sec:
                break

            last_valid_idx = idx
            scanned += 1

            bar_high = highs[idx]
            bar_low = lows[idx]

            if side == "long":
                hit_tp = bar_high >= tp_price
                hit_sl = bar_low <= sl_price
            else:
                hit_tp = bar_low <= tp_price
                hit_sl = bar_high >= sl_price

            if hit_tp and hit_sl:
                if cfg.pessimistic_same_bar_sl:
                    exit_price = sl_price
                    exit_reason = "sl"
                else:
                    exit_price = tp_price
                    exit_reason = "tp"
                exit_ts = pd.Timestamp(ts_ns[idx], tz="UTC")
                break
            elif hit_sl:
                exit_price = sl_price
                exit_reason = "sl"
                exit_ts = pd.Timestamp(ts_ns[idx], tz="UTC")
                break
            elif hit_tp:
                exit_price = tp_price
                exit_reason = "tp"
                exit_ts = pd.Timestamp(ts_ns[idx], tz="UTC")
                break
        else:
            exit_price = float(closes[last_valid_idx])
            exit_ts = pd.Timestamp(ts_ns[last_valid_idx], tz="UTC")

        if exit_reason == "horizon":
            exit_price = float(closes[last_valid_idx])
            exit_ts = pd.Timestamp(ts_ns[last_valid_idx], tz="UTC")

        if side == "long":
            gross_ret = (exit_price - entry_price) / entry_price
        else:
            gross_ret = (entry_price - exit_price) / entry_price

        net_ret = gross_ret - round_trip_cost

        trade_records.append(
            {
                "row_idx": int(row.row_idx),
                "fold_id": int(row.fold_id),
                "ticker": ticker,
                "side": side,
                "entry_ts": entry_ts,
                "exit_ts": exit_ts,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "status": "filled",
                "exit_reason": exit_reason,
                "gross_return": float(gross_ret),
                "net_return": float(net_ret),
            }
        )

    trades_df = pd.DataFrame(trade_records, columns=trade_cols)
    filled = trades_df[trades_df["status"] == "filled"]
    net_rets = filled["net_return"].to_numpy(dtype=np.float64)
    n_trades = len(net_rets)

    precision = float(np.mean(net_rets > 0.0)) if n_trades > 0 else 0.0
    profit_factor = _compute_profit_factor(net_rets)
    sharpe_ratio = _compute_sharpe(net_rets)
    max_drawdown = _compute_max_drawdown(net_rets)
    total_return = float(np.prod(1.0 + net_rets) - 1.0) if n_trades > 0 else 0.0
    wins = net_rets[net_rets > 0.0]
    losses = net_rets[net_rets < 0.0]
    avg_win = float(np.mean(wins)) if len(wins) > 0 else 0.0
    avg_loss = float(np.mean(losses)) if len(losses) > 0 else 0.0
    if n_trades > 0:
        reasons_arr = filled["exit_reason"].astype(str).to_numpy()
        tp_rate = float(np.mean(reasons_arr == "tp"))
        sl_rate = float(np.mean(reasons_arr == "sl"))
        horizon_rate = float(np.mean(reasons_arr == "horizon"))
    else:
        tp_rate = sl_rate = horizon_rate = 0.0

    fold_pfs: dict[int, float] = {}
    if n_trades > 0:
        for fid, grp in filled.groupby("fold_id", sort=True):
            fold_pfs[int(fid)] = _compute_profit_factor(grp["net_return"].to_numpy(dtype=np.float64))

    p_up_all = oof_df["p_up"].to_numpy(dtype=np.float64)
    p_up_p90 = float(np.percentile(p_up_all, 90)) if len(p_up_all) > 0 else 0.0
    p_up_max = float(np.max(p_up_all)) if len(p_up_all) > 0 else 0.0
    roc_auc_up = 0.5
    if "y_true" in oof_df.columns and len(oof_df) > 1:
        y_up_bin = (oof_df["y_true"].to_numpy(dtype=np.int64) == 1).astype(np.int64)
        if len(np.unique(y_up_bin)) == 2:
            roc_auc_up = float(roc_auc_score(y_up_bin, p_up_all))

    metrics = BacktestMetrics(
        n_signals=n_signals,
        n_trades=n_trades,
        n_missed_limit_lock=n_missed_limit_lock,
        precision=precision,
        profit_factor=profit_factor,
        sharpe_ratio=sharpe_ratio,
        max_drawdown=max_drawdown,
        total_return=total_return,
        fold_profit_factors=fold_pfs,
        roc_auc_up=roc_auc_up,
        p_up_p90=p_up_p90,
        p_up_max=p_up_max,
        avg_win=avg_win,
        avg_loss=avg_loss,
        tp_rate=tp_rate,
        sl_rate=sl_rate,
        horizon_rate=horizon_rate,
    )
    return metrics, trades_df


def _extract_top_feature_importances(
    bundle: dict[str, Any] | None,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Extract top-k feature importances (gain preferred) from the final fold LightGBM model."""
    if not bundle:
        return []
    model = bundle.get("model")
    fnames = list(bundle.get("feature_names", []))
    if model is None or not fnames:
        return []

    raw_imp: np.ndarray | None = None
    booster = getattr(model, "booster_", None)
    if booster is not None:
        try:
            raw_imp = np.asarray(booster.feature_importance(importance_type="gain"), dtype=np.float64)
        except Exception:
            raw_imp = None
    if raw_imp is None and hasattr(model, "feature_importances_"):
        raw_imp = np.asarray(getattr(model, "feature_importances_"), dtype=np.float64)
    if raw_imp is None or len(raw_imp) != len(fnames):
        return []

    total = float(raw_imp.sum())
    pairs = sorted(zip(fnames, raw_imp.tolist()), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        {
            "feature": str(name),
            "importance": float(val),
            "share": float(val / total) if total > 1e-12 else 0.0,
        }
        for name, val in pairs
        if val > 0.0
    ]


def run_ablation_backtest(
    ablation_results: dict[str, Any],
    ohlcv_df: pd.DataFrame,
    horizon_bars: int,
    cfg: BacktestConfig,
    eod_cap_time: str = "17:55",
    sweep_taus: tuple[float, ...] = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55),
    tz_name: str = "Europe/Istanbul",
) -> AblationReport:
    """Run pessimistic backtest on all 3 ablation baselines, threshold sweep, and Go/No-Go gate."""
    metrics_by_variant: dict[str, BacktestMetrics] = {}
    sweep_by_variant: dict[str, list[dict[str, Any]]] = {}
    rank_by_variant: dict[str, list[dict[str, Any]]] = {}
    precision_feed_by_variant: dict[str, list[dict[str, Any]]] = {}
    catalyst_by_variant: dict[str, dict[str, Any]] = {}
    llm_catalyst_by_variant: dict[str, dict[str, Any]] = {}
    importances_by_variant: dict[str, list[dict[str, Any]]] = {}
    tau_grid = sorted(set(float(t) for t in sweep_taus) | {float(cfg.min_confidence_tau)})

    # Pre-index OHLCV ONCE for all variants & tau sweeps (30x faster on 10M rows)
    shared_ticker_bars = build_ticker_bars_index(ohlcv_df)

    for variant in ("tech_only", "nlp_macro_only", "full_hybrid"):
        wf_res = ablation_results[variant]
        importances_by_variant[variant] = _extract_top_feature_importances(
            getattr(wf_res, "final_bundle", None),
            top_k=10,
        )
        metrics, _trades = simulate_head_backtest(
            oof_df=wf_res.oof_df,
            ohlcv_df=ohlcv_df,
            horizon_bars=horizon_bars,
            cfg=cfg,
            eod_cap_time=eod_cap_time,
            ticker_bars=shared_ticker_bars,
        )
        metrics_by_variant[variant] = metrics

        # High-Impact KAP Catalyst breakdown (YENI_IS, FINANSAL_RAPOR, TEMETTU, SERMAYE)
        if "disclosureClass" in wf_res.oof_df.columns and len(wf_res.oof_df) > 0:
            cat_df = wf_res.oof_df[
                wf_res.oof_df["disclosureClass"].isin(_HIGH_IMPACT_KAP_CLASSES)
            ]
            cat_cfg = cfg.model_copy(update={"min_confidence_tau": 0.45})
            cat_m, _ = simulate_head_backtest(
                oof_df=cat_df,
                ohlcv_df=ohlcv_df,
                horizon_bars=horizon_bars,
                cfg=cat_cfg,
                eod_cap_time=eod_cap_time,
                ticker_bars=shared_ticker_bars,
            )
            catalyst_by_variant[variant] = {
                "n_events": int(len(cat_df)),
                "roc_auc_up": cat_m.roc_auc_up,
                "n_trades_at_045": cat_m.n_trades,
                "precision_at_045": cat_m.precision,
                "profit_factor_at_045": cat_m.profit_factor,
            }

        # Qwen2.5-7B High-Impact Catalyst breakdown (llm_is_catalyst == 1 & llm_materiality >= 2)
        if (
            "llm_is_catalyst" in wf_res.oof_df.columns
            and "llm_materiality" in wf_res.oof_df.columns
            and len(wf_res.oof_df) > 0
        ):
            llm_cat_df = wf_res.oof_df[
                (wf_res.oof_df["llm_is_catalyst"] >= 0.5)
                & (wf_res.oof_df["llm_materiality"] >= 2.0)
            ]
            if len(llm_cat_df) > 0:
                llm_m, _ = simulate_head_backtest(
                    oof_df=llm_cat_df,
                    ohlcv_df=ohlcv_df,
                    horizon_bars=horizon_bars,
                    cfg=cfg,
                    eod_cap_time=eod_cap_time,
                    ticker_bars=shared_ticker_bars,
                )
                llm_catalyst_by_variant[variant] = {
                    "n_events": int(len(llm_cat_df)),
                    "roc_auc_up": llm_m.roc_auc_up,
                    "n_trades": llm_m.n_trades,
                    "precision": llm_m.precision,
                    "profit_factor": llm_m.profit_factor,
                }

        rows: list[dict[str, Any]] = []
        for tau in tau_grid:
            sweep_cfg = cfg.model_copy(update={"min_confidence_tau": tau})
            sm, _ = simulate_head_backtest(
                oof_df=wf_res.oof_df,
                ohlcv_df=ohlcv_df,
                horizon_bars=horizon_bars,
                cfg=sweep_cfg,
                eod_cap_time=eod_cap_time,
                ticker_bars=shared_ticker_bars,
            )
            rows.append(
                {
                    "tau": tau,
                    "n_signals": sm.n_signals,
                    "n_trades": sm.n_trades,
                    "precision": sm.precision,
                    "profit_factor": sm.profit_factor,
                    "sharpe_ratio": sm.sharpe_ratio,
                    "total_return": sm.total_return,
                }
            )
        sweep_by_variant[variant] = rows

        # Per-fold Top-Q% rank evaluation (immune to calibration drift across regimes)
        rank_rows: list[dict[str, Any]] = []
        if len(wf_res.oof_df) > 0:
            zero_tau_cfg = cfg.model_copy(update={"min_confidence_tau": 0.0})
            for top_q in (0.05, 0.10, 0.20):
                selected_parts = []
                for _fid, grp in wf_res.oof_df.groupby("fold_id", sort=True):
                    k = max(1, int(math.ceil(len(grp) * top_q)))
                    selected_parts.append(grp.nlargest(k, "p_up"))
                top_df = pd.concat(selected_parts, ignore_index=True) if selected_parts else wf_res.oof_df.iloc[0:0]
                rm, _ = simulate_head_backtest(
                    oof_df=top_df,
                    ohlcv_df=ohlcv_df,
                    horizon_bars=horizon_bars,
                    cfg=zero_tau_cfg,
                    eod_cap_time=eod_cap_time,
                    ticker_bars=shared_ticker_bars,
                )
                rank_rows.append(
                    {
                        "top_pct": int(round(top_q * 100)),
                        "n_trades": rm.n_trades,
                        "precision": rm.precision,
                        "profit_factor": rm.profit_factor,
                        "sharpe_ratio": rm.sharpe_ratio,
                        "total_return": rm.total_return,
                    }
                )
        rank_by_variant[variant] = rank_rows

        # Precision-First Signal Feed Evaluation (Target Hit Precision y_true==1 + Bot +1% Hit)
        pfeed_rows: list[dict[str, Any]] = []
        if len(wf_res.oof_df) > 0 and "y_true" in wf_res.oof_df.columns:
            oof_v = wf_res.oof_df.copy()
            oof_v["_hit_1pct"] = _compute_mfe_hit_flags(
                oof_v,
                ticker_bars=shared_ticker_bars,
                horizon_bars=horizon_bars,
                eod_cap_time=eod_cap_time,
                tz_name=tz_name,
                target_pct=0.010,
                max_adverse_pct=0.025,
            )
            base_rate = float(np.mean(oof_v["y_true"].to_numpy() == 1))
            base_1pct = float(np.mean(oof_v["_hit_1pct"].to_numpy() > 0.5))

            def _eval_bucket(bucket_name: str, sub_df: pd.DataFrame) -> None:
                n_ev = int(len(sub_df))
                if n_ev == 0:
                    return
                hit_prec = float(np.mean(sub_df["y_true"].to_numpy() == 1))
                hit_1p = float(np.mean(sub_df["_hit_1pct"].to_numpy() > 0.5))
                lift_pp = (hit_prec - base_rate) * 100.0
                pfeed_rows.append(
                    {
                        "bucket": bucket_name,
                        "n_events": n_ev,
                        "base_rate": base_rate,
                        "target_precision": hit_prec,
                        "lift_pp": lift_pp,
                        "hit_1pct": hit_1p,
                        "base_1pct": base_1pct,
                        "mean_p_up": float(sub_df["p_up"].mean()),
                    }
                )

            for top_q, lbl in ((0.02, "Top 2% (+10p)"), (0.05, "Top 5% (+10p)"), (0.10, "Top 10% (+5p)"), (0.20, "Top 20%")):
                parts = [
                    grp.nlargest(max(1, int(math.ceil(len(grp) * top_q))), "p_up")
                    for _fid, grp in oof_v.groupby("fold_id", sort=True)
                ]
                _eval_bucket(lbl, pd.concat(parts, ignore_index=True))

            # High-Consensus Top 5% (ensemble agreement: p_up_std <= fold median)
            if "p_up_std" in oof_v.columns and float(oof_v["p_up_std"].max()) > 0.0:
                cons_parts = []
                for _fid, grp in oof_v.groupby("fold_id", sort=True):
                    med_std = float(grp["p_up_std"].median())
                    agreed = grp.loc[grp["p_up_std"] <= med_std]
                    if len(agreed) > 0:
                        k = max(1, int(math.ceil(len(grp) * 0.05)))
                        cons_parts.append(agreed.nlargest(min(k, len(agreed)), "p_up"))
                if cons_parts:
                    _eval_bucket("Consensus Top 5% (+10p)", pd.concat(cons_parts, ignore_index=True))

            # Bottom 5% (-10 puan Veto / Risk signal)
            bot_parts = [
                grp.nsmallest(max(1, int(math.ceil(len(grp) * 0.05))), "p_up")
                for _fid, grp in oof_v.groupby("fold_id", sort=True)
            ]
            _eval_bucket("Bottom 5% (-10p Veto)", pd.concat(bot_parts, ignore_index=True))

        precision_feed_by_variant[variant] = pfeed_rows

    tech_m = metrics_by_variant["tech_only"]
    full_m = metrics_by_variant["full_hybrid"]

    reasons: list[str] = []

    cond1 = full_m.profit_factor > float(cfg.min_profit_factor_gate)
    reasons.append(
        f"[{'PASS' if cond1 else 'FAIL'}] full_hybrid PF ({full_m.profit_factor:.3f}) > gate ({cfg.min_profit_factor_gate:.2f})"
    )

    cond2 = (full_m.profit_factor > tech_m.profit_factor) and (
        full_m.total_return > tech_m.total_return
    )
    reasons.append(
        f"[{'PASS' if cond2 else 'FAIL'}] full_hybrid beats tech_only (PF {full_m.profit_factor:.3f} vs {tech_m.profit_factor:.3f}; Ret {full_m.total_return:.4f} vs {tech_m.total_return:.4f})"
    )

    fold_pfs = full_m.fold_profit_factors
    if len(fold_pfs) == 0:
        cond3 = False
        positive_ratio = 0.0
    else:
        positive_folds = sum(1 for pf in fold_pfs.values() if pf > 1.0)
        positive_ratio = positive_folds / len(fold_pfs)
        cond3 = positive_ratio >= 0.5
    reasons.append(
        f"[{'PASS' if cond3 else 'FAIL'}] full_hybrid profitable folds ratio ({positive_ratio:.2%}) >= 50%"
    )

    # Independent KAP Module Evaluation (evaluated on full_hybrid OOF rows)
    kap_module_rows: list[dict[str, Any]] = []
    full_oof = ablation_results["full_hybrid"].oof_df if "full_hybrid" in ablation_results else pd.DataFrame()
    if len(full_oof) > 0 and "kap_signal_score" in full_oof.columns and "y_true" in full_oof.columns:
        base_rate_all = float(np.mean(full_oof["y_true"].to_numpy() == 1))
        k_sig = pd.to_numeric(full_oof["kap_signal_score"], errors="coerce").fillna(0.0).to_numpy()
        zero_tau_cfg = cfg.model_copy(update={"min_confidence_tau": 0.0})

        def _eval_kap_slice(label: str, mask: np.ndarray) -> None:
            sub = full_oof.loc[mask]
            n_ev = int(len(sub))
            if n_ev == 0:
                return
            hit_prec = float(np.mean(sub["y_true"].to_numpy() == 1))
            km, _ = simulate_head_backtest(
                oof_df=sub,
                ohlcv_df=ohlcv_df,
                horizon_bars=horizon_bars,
                cfg=zero_tau_cfg,
                eod_cap_time=eod_cap_time,
                ticker_bars=shared_ticker_bars,
            )
            kap_module_rows.append(
                {
                    "slice": label,
                    "n_events": n_ev,
                    "base_rate": base_rate_all,
                    "target_precision": hit_prec,
                    "lift_pp": (hit_prec - base_rate_all) * 100.0,
                    "n_trades": km.n_trades,
                    "profit_factor": km.profit_factor,
                    "total_return": km.total_return,
                }
            )

        _eval_kap_slice("KAP Bullish (score >= +0.8)", k_sig >= 0.8)
        _eval_kap_slice("KAP Strong Bullish (score >= +1.2)", k_sig >= 1.2)
        _eval_kap_slice("KAP Bearish/Bedelli Veto (score <= -0.8)", k_sig <= -0.8)
        # Hybrid + KAP intersection (KAP Bullish & top 25% of full_hybrid p_up)
        p75 = float(np.quantile(full_oof["p_up"].to_numpy(), 0.75)) if len(full_oof) > 0 else 0.5
        _eval_kap_slice("KAP Bullish + Hybrid Top 25%", (k_sig >= 0.8) & (full_oof["p_up"].to_numpy() >= p75))

    # 4-Layer Sniper Confluence Evaluation (Multi-Layer High-Precision Bot Feed)
    sniper_rows: list[dict[str, Any]] = []
    if len(full_oof) > 0 and "y_true" in full_oof.columns:
        sf = full_oof.copy()
        sf["_hit_1pct"] = _compute_mfe_hit_flags(
            sf,
            ticker_bars=shared_ticker_bars,
            horizon_bars=horizon_bars,
            eod_cap_time=eod_cap_time,
            tz_name=tz_name,
            target_pct=0.010,
            max_adverse_pct=0.025,
        )
        base_15 = float(np.mean(sf["y_true"].to_numpy() == 1))
        base_10 = float(np.mean(sf["_hit_1pct"].to_numpy() > 0.5))
        zero_tau_cfg = cfg.model_copy(update={"min_confidence_tau": 0.0})

        def _col(name: str, default: float = 0.0) -> np.ndarray:
            if name in sf.columns:
                return pd.to_numeric(sf[name], errors="coerce").fillna(default).to_numpy(dtype=np.float64)
            return np.full(len(sf), default, dtype=np.float64)

        llm_cat = _col("llm_is_catalyst", 0.0)
        llm_dir = _col("llm_direction", 0.0)
        llm_pr = _col("llm_priced_in", 0.0)
        llm_conf = _col("llm_confidence", 0.0)
        kap_sig = _col("kap_signal_score", 0.0)
        kap_bedelli = _col("kap_bedelli_pct", 0.0)
        bench_1h = _col("bench_ret_1h", 0.0)
        ret_5d = _col("ret_5d", 0.0)
        p_up_arr = _col("p_up", 0.0)
        p_std_arr = _col("p_up_std", 0.0)

        # Auto-detect intraday vs overnight tape columns
        has_intraday_bar = "news_bar_ret" in sf.columns and bool(sf["news_bar_ret"].notna().any())
        if has_intraday_bar:
            nb_ret = _col("news_bar_ret", 0.0)
            nb_vol = _col("news_bar_vol_ratio", 0.0)
            nb_cpos = _col("news_bar_close_pos", 0.5)
            tape_ok = (nb_ret > 0.0) & (nb_vol >= 1.2) & (nb_cpos >= 0.5)
        else:
            f5_ret = _col("first_5m_ret", 0.0)
            gap = _col("opening_gap_ratio", 0.0)
            tape_ok = (f5_ret > 0.0) & (gap < 0.035)

        no_bedelli = (kap_bedelli <= 0.0) & (kap_sig > -0.8)
        l1_fresh_cat = (((llm_cat >= 0.5) & (llm_dir >= 1.0) & (llm_pr < 0.5)) | (kap_sig >= 1.2)) & no_bedelli
        l2_tape = l1_fresh_cat & tape_ok
        l3_regime = l2_tape & (bench_1h > -0.005) & (ret_5d < 0.12)

        # Per-fold top-Q% masks for ML consensus (strictly causal per fold)
        top25_mask = np.zeros(len(sf), dtype=bool)
        top15_cons_mask = np.zeros(len(sf), dtype=bool)
        top10_mask = np.zeros(len(sf), dtype=bool)
        top5_mask = np.zeros(len(sf), dtype=bool)
        bot5_mask = np.zeros(len(sf), dtype=bool)
        for _fid, grp in sf.groupby("fold_id", sort=True):
            idx = grp.index.to_numpy()
            q75 = float(grp["p_up"].quantile(0.75))
            q85 = float(grp["p_up"].quantile(0.85))
            q90 = float(grp["p_up"].quantile(0.90))
            q95 = float(grp["p_up"].quantile(0.95))
            q05 = float(grp["p_up"].quantile(0.05))
            med_std = float(grp["p_up_std"].median()) if "p_up_std" in grp.columns else 1.0
            top25_mask[idx] = grp["p_up"].to_numpy() >= q75
            top15_cons_mask[idx] = (grp["p_up"].to_numpy() >= q85) & (
                grp["p_up_std"].to_numpy() <= med_std if "p_up_std" in grp.columns else True
            )
            top10_mask[idx] = grp["p_up"].to_numpy() >= q90
            top5_mask[idx] = grp["p_up"].to_numpy() >= q95
            bot5_mask[idx] = grp["p_up"].to_numpy() <= q05

        high_conf = (llm_conf >= 2.0) | (kap_sig >= 1.2)
        l4_full = l3_regime & top25_mask
        l5_tight = l3_regime & top10_mask & high_conf
        l5_sniper = l3_regime & top5_mask
        l4_ultra = (l1_fresh_cat & (bench_1h > -0.005) & (ret_5d < 0.12)) & top15_cons_mask
        hard_veto = bot5_mask | (kap_sig <= -0.8) | (kap_bedelli > 0.0)

        def _eval_sniper(label: str, mask: np.ndarray) -> None:
            sub = sf.loc[mask]
            n_ev = int(len(sub))
            if n_ev == 0:
                return
            hit15 = float(np.mean(sub["y_true"].to_numpy() == 1))
            hit10 = float(np.mean(sub["_hit_1pct"].to_numpy() > 0.5))
            sm, _ = simulate_head_backtest(
                oof_df=sub,
                ohlcv_df=ohlcv_df,
                horizon_bars=horizon_bars,
                cfg=zero_tau_cfg,
                eod_cap_time=eod_cap_time,
                ticker_bars=shared_ticker_bars,
            )
            sniper_rows.append(
                {
                    "layer": label,
                    "n_events": n_ev,
                    "base_15": base_15,
                    "hit_15": hit15,
                    "lift_15_pp": (hit15 - base_15) * 100.0,
                    "base_10": base_10,
                    "hit_10": hit10,
                    "lift_10_pp": (hit10 - base_10) * 100.0,
                    "n_trades": sm.n_trades,
                    "profit_factor": sm.profit_factor,
                    "total_return": sm.total_return,
                }
            )

        _eval_sniper("L1: Fresh Catalyst (LLM/KAP, No Bedelli)", l1_fresh_cat)
        _eval_sniper("L2: L1 + Tape/Volume Confirmation", l2_tape)
        _eval_sniper("L3: L2 + Market & Exhaustion Guard", l3_regime)
        _eval_sniper("L4: Full 4-Layer Confluence (L3 + Hybrid Top 25%)", l4_full)
        _eval_sniper("L5-Tight: L3 + Hybrid Top 10% + High Conf", l5_tight)
        _eval_sniper("L5-Sniper: L3 + Hybrid Top 5%", l5_sniper)
        _eval_sniper("L4-Ultra: Fresh Cat + Regime + Consensus Top 15%", l4_ultra)
        _eval_sniper("Hard Veto Lane (Bottom 5% OR Bedelli/Neg KAP)", hard_veto)

    # Dual-Brain Super-Consensus Sniper Evaluation (tech_only ∩ full_hybrid ∩ Green XU100 ∩ Clean Start)
    super_rows: list[dict[str, Any]] = []
    tech_oof = ablation_results["tech_only"].oof_df if "tech_only" in ablation_results else pd.DataFrame()
    if len(full_oof) > 0 and len(tech_oof) > 0 and "y_true" in full_oof.columns:
        sc = full_oof.merge(
            tech_oof[["fold_id", "row_idx", "p_up"]].rename(columns={"p_up": "tech_p_up"}),
            on=["fold_id", "row_idx"],
            how="inner",
        )
        if len(sc) > 0:
            sc["_hit_1pct"] = _compute_mfe_hit_flags(
                sc,
                ticker_bars=shared_ticker_bars,
                horizon_bars=horizon_bars,
                eod_cap_time=eod_cap_time,
                tz_name=tz_name,
                target_pct=0.010,
                max_adverse_pct=0.025,
            )
            sc_base_y = float(np.mean(sc["y_true"].to_numpy() == 1))
            sc_base_10 = float(np.mean(sc["_hit_1pct"].to_numpy() > 0.5))
            zero_tau_cfg = cfg.model_copy(update={"min_confidence_tau": 0.0})

            def _sc_col(name: str, default: float = 0.0) -> np.ndarray:
                if name in sc.columns:
                    return pd.to_numeric(sc[name], errors="coerce").fillna(default).to_numpy(dtype=np.float64)
                return np.full(len(sc), default, dtype=np.float64)

            kap_sig = _sc_col("kap_signal_score", 0.0)
            kap_bed = _sc_col("kap_bedelli_pct", 0.0)
            llm_cat = _sc_col("llm_is_catalyst", 0.0)
            llm_dir = _sc_col("llm_direction", 0.0)
            b1h = _sc_col("bench_ret_1h", 0.0)
            b1d = _sc_col("bench_ret_1d", 0.0)
            r5d = _sc_col("ret_5d", 0.0)
            no_bed = (kap_bed <= 0.0) & (kap_sig > -0.8)
            green_xu = (b1d >= 0.0) & (b1h >= 0.0)

            has_intra = "news_bar_ret" in sc.columns and bool(sc["news_bar_ret"].notna().any())
            if has_intra:
                clean_start = (_sc_col("news_bar_ret", 0.0) > 0.0) & (r5d < 0.08)
            else:
                gap_arr = _sc_col("opening_gap_ratio", 0.0)
                clean_start = (gap_arr >= 0.0) & (gap_arr <= 0.025) & (r5d < 0.08)

            dual_15 = np.zeros(len(sc), dtype=bool)
            dual_10 = np.zeros(len(sc), dtype=bool)
            dual_05 = np.zeros(len(sc), dtype=bool)
            low_std = np.ones(len(sc), dtype=bool)
            for _fid, grp in sc.groupby("fold_id", sort=True):
                idx = grp.index.to_numpy()
                hp = grp["p_up"].to_numpy()
                tp = grp["tech_p_up"].to_numpy()
                dual_15[idx] = (hp >= float(np.quantile(hp, 0.85))) & (tp >= float(np.quantile(tp, 0.85)))
                dual_10[idx] = (hp >= float(np.quantile(hp, 0.90))) & (tp >= float(np.quantile(tp, 0.90)))
                dual_05[idx] = (hp >= float(np.quantile(hp, 0.95))) & (tp >= float(np.quantile(tp, 0.95)))
                if "p_up_std" in grp.columns:
                    low_std[idx] = grp["p_up_std"].to_numpy() <= float(grp["p_up_std"].median())

            llm_pr = _sc_col("llm_priced_in", 0.0)
            fresh_cat = ((llm_cat >= 0.5) & (llm_dir >= 1.0)) | (kap_sig >= 0.8)
            strict_fresh_cat = ((llm_cat >= 0.5) & (llm_dir >= 1.0) & (llm_pr < 0.5)) | (kap_sig >= 1.2)
            tape_pos = (_sc_col("news_bar_ret", 0.0) > 0.0) if has_intra else (_sc_col("first_5m_ret", 0.0) > 0.0)

            def _eval_sc(label: str, mask: np.ndarray) -> None:
                sub = sc.loc[mask]
                n_ev = int(len(sub))
                if n_ev == 0:
                    return
                hy = float(np.mean(sub["y_true"].to_numpy() == 1))
                h10 = float(np.mean(sub["_hit_1pct"].to_numpy() > 0.5))
                sm, _ = simulate_head_backtest(
                    oof_df=sub.assign(p_up=1.0, p_down=0.0),
                    ohlcv_df=ohlcv_df,
                    horizon_bars=horizon_bars,
                    cfg=zero_tau_cfg,
                    eod_cap_time=eod_cap_time,
                    ticker_bars=shared_ticker_bars,
                )
                super_rows.append(
                    {
                        "tier": label,
                        "n_events": n_ev,
                        "hit_y": hy,
                        "lift_y_pp": (hy - sc_base_y) * 100.0,
                        "hit_10": h10,
                        "lift_10_pp": (h10 - sc_base_10) * 100.0,
                        "n_trades": sm.n_trades,
                        "profit_factor": sm.profit_factor,
                        "total_return": sm.total_return,
                    }
                )

            _eval_sc("SC-1: Dual-Brain Top 15% (Tech ∩ Hybrid)", dual_15 & no_bed)
            _eval_sc("SC-2: Dual-Brain Top 10% (Tech ∩ Hybrid)", dual_10 & no_bed)
            _eval_sc("SC-3: Dual-Brain Top 10% + Green XU100", dual_10 & no_bed & green_xu)
            _eval_sc("SC-4: Dual-Brain Top 10% + Green XU100 + Clean Start", dual_10 & no_bed & green_xu & clean_start)
            _eval_sc("SC-5: Dual-Brain Top 5% + Green XU100 (Ultra-Sniper)", dual_05 & no_bed & green_xu)
            _eval_sc("SC-6: Dual-Brain Top 15% + Green XU100 + Fresh Catalyst", dual_15 & no_bed & green_xu & fresh_cat)
            _eval_sc("SC-7: Diamond-10 (Dual Top 10% + Green XU100 + Strict Cat + Low Std)", dual_10 & no_bed & green_xu & strict_fresh_cat & low_std)
            _eval_sc("SC-8: Diamond-5 (Dual Top 5% + Green XU100 + Tape + Low Exhaust)", dual_05 & no_bed & green_xu & tape_pos & (r5d < 0.08))

    # Institutional Pre-Production Stress Tests (Leave-Top-3-Out, 36 bps RT Cost, +5m Extra Latency)
    stress_rows: list[dict[str, Any]] = []
    if len(full_oof) > 0 and len(tech_oof) > 0 and "y_true" in full_oof.columns and len(sc) > 0:
        zero_tau_base = cfg.model_copy(update={"min_confidence_tau": 0.0})
        heavy_cost_cfg = cfg.model_copy(
            update={"min_confidence_tau": 0.0, "one_way_cost_bps": max(18, int(cfg.one_way_cost_bps) + 6)}
        )

        def _delay_entry_5m(sub_df: pd.DataFrame) -> pd.DataFrame:
            delayed_rows: list[dict[str, Any]] = []
            ts_series = _ensure_utc_ns(sub_df["entry_ts"])
            for idx_i, row in enumerate(sub_df.itertuples(index=False)):
                tk = str(row.ticker)
                bars = shared_ticker_bars.get(tk)
                if bars is None:
                    continue
                t0 = pd.Timestamp(ts_series.iloc[idx_i])
                t_next = t0 + pd.Timedelta(minutes=5)
                t_next_ns = int(t_next.as_unit("ns").value)
                pos = int(np.searchsorted(bars["ts_ns"], t_next_ns, side="left"))
                if pos >= len(bars["ts_ns"]):
                    continue
                if bars["local_dates"][pos] != t0.tz_convert(tz_name).date():
                    continue
                new_open = float(bars["open"][pos])
                if not np.isfinite(new_open) or new_open <= 0.0:
                    continue
                rdict = sub_df.iloc[idx_i].to_dict()
                rdict["entry_ts"] = pd.Timestamp(int(bars["ts_ns"][pos]), unit="ns", tz="UTC")
                rdict["entry_price"] = np.float32(new_open)
                delayed_rows.append(rdict)
            if not delayed_rows:
                return sub_df.iloc[0:0].copy()
            return pd.DataFrame(delayed_rows)

        def _run_stress(label: str, mask: np.ndarray) -> None:
            sub = sc.loc[mask].copy()
            if len(sub) < 5:
                return
            sub_sig = sub.assign(p_up=1.0, p_down=0.0)
            base_m, base_tr = simulate_head_backtest(
                oof_df=sub_sig,
                ohlcv_df=ohlcv_df,
                horizon_bars=horizon_bars,
                cfg=zero_tau_base,
                eod_cap_time=eod_cap_time,
                ticker_bars=shared_ticker_bars,
            )
            filled_rets = (
                base_tr.loc[base_tr["status"] == "filled", "net_return"]
                .dropna()
                .to_numpy(dtype=np.float64)
            )
            if len(filled_rets) > 3:
                trimmed = np.sort(filled_rets)[:-3]
                pf_no3 = _compute_profit_factor(trimmed)
                ret_no3 = float(np.prod(1.0 + trimmed) - 1.0)
            else:
                pf_no3, ret_no3 = 0.0, 0.0

            heavy_m, _ = simulate_head_backtest(
                oof_df=sub_sig,
                ohlcv_df=ohlcv_df,
                horizon_bars=horizon_bars,
                cfg=heavy_cost_cfg,
                eod_cap_time=eod_cap_time,
                ticker_bars=shared_ticker_bars,
            )

            delayed_df = _delay_entry_5m(sub_sig)
            if len(delayed_df) > 0:
                lat_m, _ = simulate_head_backtest(
                    oof_df=delayed_df,
                    ohlcv_df=ohlcv_df,
                    horizon_bars=max(1, int(horizon_bars) - 1),
                    cfg=zero_tau_base,
                    eod_cap_time=eod_cap_time,
                    ticker_bars=shared_ticker_bars,
                )
            else:
                lat_m = base_m

            stress_rows.append(
                {
                    "tier": label,
                    "n_trades": base_m.n_trades,
                    "base_pf": base_m.profit_factor,
                    "base_ret": base_m.total_return,
                    "no_top3_pf": pf_no3,
                    "no_top3_ret": ret_no3,
                    "heavy_cost_pf": heavy_m.profit_factor,
                    "heavy_cost_ret": heavy_m.total_return,
                    "latency_5m_pf": lat_m.profit_factor,
                    "latency_5m_ret": lat_m.total_return,
                }
            )

        _run_stress("SC-3: Dual Top 10% + Green XU100", dual_10 & no_bed & green_xu)
        _run_stress("SC-5: Dual Top 5% + Green XU100", dual_05 & no_bed & green_xu)
        _run_stress("SC-4: Dual Top 10% + Green XU100 + Clean", dual_10 & no_bed & green_xu & clean_start)
        _run_stress("SC-1: Dual Top 15% (Broad Core)", dual_15 & no_bed)
        _run_stress("Hard Veto Lane (Shield Verification)", (~no_bed) | (sc["p_up"].to_numpy() <= float(np.quantile(sc["p_up"].to_numpy(), 0.05))))

    # Final Gate: SC-5 Fold-by-Fold Distribution + Green-XU100 Controlled Baseline Alpha
    sc5_val: dict[str, Any] = {}
    if len(full_oof) > 0 and len(tech_oof) > 0 and "y_true" in full_oof.columns and len(sc) > 0:
        sc5_mask = dual_05 & no_bed & green_xu
        green_base_sub = sc.loc[green_xu].copy()
        sc5_sub = sc.loc[sc5_mask].copy()
        if len(green_base_sub) > 0 and len(sc5_sub) > 0:
            zero_tau_v = cfg.model_copy(update={"min_confidence_tau": 0.0})
            gb_m, gb_tr = simulate_head_backtest(
                oof_df=green_base_sub.assign(p_up=1.0, p_down=0.0),
                ohlcv_df=ohlcv_df,
                horizon_bars=horizon_bars,
                cfg=zero_tau_v,
                eod_cap_time=eod_cap_time,
                ticker_bars=shared_ticker_bars,
            )
            sc5_m, sc5_tr = simulate_head_backtest(
                oof_df=sc5_sub.assign(p_up=1.0, p_down=0.0),
                ohlcv_df=ohlcv_df,
                horizon_bars=horizon_bars,
                cfg=zero_tau_v,
                eod_cap_time=eod_cap_time,
                ticker_bars=shared_ticker_bars,
            )
            gb_rets = gb_tr.loc[gb_tr["status"] == "filled", "net_return"].dropna().to_numpy(dtype=np.float64)
            sc5_rets = sc5_tr.loc[sc5_tr["status"] == "filled", "net_return"].dropna().to_numpy(dtype=np.float64)

            fold_breakdown: list[dict[str, Any]] = []
            for fid, grp in sc5_sub.groupby("fold_id", sort=True):
                fm, ftr = simulate_head_backtest(
                    oof_df=grp.assign(p_up=1.0, p_down=0.0),
                    ohlcv_df=ohlcv_df,
                    horizon_bars=horizon_bars,
                    cfg=zero_tau_v,
                    eod_cap_time=eod_cap_time,
                    ticker_bars=shared_ticker_bars,
                )
                fold_breakdown.append(
                    {
                        "fold_id": int(fid),
                        "n_events": int(len(grp)),
                        "n_trades": int(fm.n_trades),
                        "hit_y": float(np.mean(grp["y_true"].to_numpy() == 1)),
                        "hit_10": float(np.mean(grp["_hit_1pct"].to_numpy() > 0.5)),
                        "profit_factor": float(fm.profit_factor),
                        "total_return": float(fm.total_return),
                    }
                )

            active_folds = [f for f in fold_breakdown if f["n_trades"] > 0]
            pos_folds = sum(1 for f in active_folds if f["profit_factor"] > 1.0)
            sc5_val = {
                "green_base": {
                    "n_events": int(len(green_base_sub)),
                    "n_trades": int(gb_m.n_trades),
                    "hit_y": float(np.mean(green_base_sub["y_true"].to_numpy() == 1)),
                    "hit_10": float(np.mean(green_base_sub["_hit_1pct"].to_numpy() > 0.5)),
                    "profit_factor": float(gb_m.profit_factor),
                    "total_return": float(gb_m.total_return),
                    "avg_net_bps": float(np.mean(gb_rets) * 10000.0) if len(gb_rets) > 0 else 0.0,
                },
                "sc5": {
                    "n_events": int(len(sc5_sub)),
                    "n_trades": int(sc5_m.n_trades),
                    "hit_y": float(np.mean(sc5_sub["y_true"].to_numpy() == 1)),
                    "hit_10": float(np.mean(sc5_sub["_hit_1pct"].to_numpy() > 0.5)),
                    "profit_factor": float(sc5_m.profit_factor),
                    "total_return": float(sc5_m.total_return),
                    "avg_net_bps": float(np.mean(sc5_rets) * 10000.0) if len(sc5_rets) > 0 else 0.0,
                },
                "profitable_folds": int(pos_folds),
                "active_folds": int(len(active_folds)),
                "folds": fold_breakdown,
            }

    return AblationReport(
        results=metrics_by_variant,
        gate_passed=bool(cond1 and cond2 and cond3),
        gate_reasons=reasons,
        threshold_sweep=sweep_by_variant,
        rank_decile_sweep=rank_by_variant,
        precision_feed=precision_feed_by_variant,
        catalyst_breakdown=catalyst_by_variant,
        llm_catalyst_breakdown=llm_catalyst_by_variant,
        kap_module_breakdown=kap_module_rows,
        sniper_confluence=sniper_rows,
        super_consensus=super_rows,
        stress_tests=stress_rows,
        sc5_validation=sc5_val,
        feature_importances=importances_by_variant,
    )


def format_ablation_markdown(report: AblationReport) -> str:
    """Render AblationReport as a readable Markdown table + threshold sweep + Go/No-Go verdict."""
    lines = [
        "# Phase 1 MVP — 3-Way Ablation Backtest Report",
        "",
        f"**Go/No-Go Gate:** `{'PASSED' if report.gate_passed else 'FAILED'}`",
        "",
        "| Variant | ROC-AUC (UP) | P_up P90 / Max | Signals | Trades | Missed | Precision | Profit Factor | Sharpe | Max DD | Total Return |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant in ("tech_only", "nlp_macro_only", "full_hybrid"):
        if variant not in report.results:
            continue
        m = report.results[variant]
        pf_str = "inf" if math.isinf(m.profit_factor) else f"{m.profit_factor:.3f}"
        lines.append(
            f"| `{variant}` | {m.roc_auc_up:.3f} | {m.p_up_p90:.2f} / {m.p_up_max:.2f} | "
            f"{m.n_signals} | {m.n_trades} | {m.n_missed_limit_lock} | "
            f"{m.precision:.2%} | {pf_str} | {m.sharpe_ratio:.3f} | {m.max_drawdown:.2%} | {m.total_return:.2%} |"
        )
    lines.append("")
    lines.append("## Exit Diagnostics (Avg Win/Loss & TP/SL/Horizon Share)")
    lines.append("")
    lines.append("| Variant | Avg Win | Avg Loss | TP % | SL % | Horizon % |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for variant in ("tech_only", "nlp_macro_only", "full_hybrid"):
        if variant not in report.results:
            continue
        m = report.results[variant]
        lines.append(
            f"| `{variant}` | {m.avg_win:+.2%} | {m.avg_loss:+.2%} | "
            f"{m.tp_rate:.1%} | {m.sl_rate:.1%} | {m.horizon_rate:.1%} |"
        )

    lines.append("")
    lines.append("## Gate Criteria")
    for reason in report.gate_reasons:
        lines.append(f"- {reason}")

    if report.threshold_sweep:
        lines.append("")
        lines.append("## Threshold Sweep (`full_hybrid` vs `tech_only` vs `nlp_macro_only`)")
        lines.append("")
        lines.append("| Variant | tau | Signals | Trades | Precision | Profit Factor | Sharpe | Total Return |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for variant in ("tech_only", "nlp_macro_only", "full_hybrid"):
            for row in report.threshold_sweep.get(variant, []):
                pf_val = float(row["profit_factor"])
                pf_str = "inf" if math.isinf(pf_val) else f"{pf_val:.3f}"
                lines.append(
                    f"| `{variant}` | {row['tau']:.2f} | {row['n_signals']} | {row['n_trades']} | "
                    f"{row['precision']:.2%} | {pf_str} | {row['sharpe_ratio']:.3f} | {row['total_return']:.2%} |"
                )

    if report.precision_feed and any(report.precision_feed.values()):
        lines.append("")
        lines.append("## Precision-First Signal Feed Evaluation (`+1.5%` Target & `+1.0%` Bot Reaction)")
        lines.append("")
        lines.append("| Variant | Bucket | Events | Base (+1.5%) | Hit (+1.5%) | Lift | Bot Hit (+1.0%) | Avg `p_up` |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for variant in ("tech_only", "nlp_macro_only", "full_hybrid"):
            for row in report.precision_feed.get(variant, []):
                h10 = row.get("hit_1pct", 0.0)
                lines.append(
                    f"| `{variant}` | {row['bucket']} | {row['n_events']} | "
                    f"{row['base_rate']:.2%} | **{row['target_precision']:.2%}** | "
                    f"{row['lift_pp']:+.2f} pp | **{h10:.2%}** | {row['mean_p_up']:.3f} |"
                )

    if report.rank_decile_sweep and any(report.rank_decile_sweep.values()):
        lines.append("")
        lines.append("## Per-Fold Top-Rank Evaluation (Top 5% / 10% / 20% by `p_up`)")
        lines.append("")
        lines.append("| Variant | Top % | Trades | Precision | Profit Factor | Sharpe | Total Return |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for variant in ("tech_only", "nlp_macro_only", "full_hybrid"):
            for row in report.rank_decile_sweep.get(variant, []):
                pf_val = float(row["profit_factor"])
                pf_str = "inf" if math.isinf(pf_val) else f"{pf_val:.3f}"
                lines.append(
                    f"| `{variant}` | Top {row['top_pct']}% | {row['n_trades']} | "
                    f"{row['precision']:.2%} | {pf_str} | {row['sharpe_ratio']:.3f} | {row['total_return']:.2%} |"
                )

    if report.catalyst_breakdown:
        lines.append("")
        lines.append("## High-Impact KAP Catalyst Breakdown (`YENI_IS`, `FINANSAL_RAPOR`, `TEMETTU`, `SERMAYE`)")
        lines.append("")
        lines.append("| Variant | Catalyst Events | ROC-AUC (UP) | Trades @0.45 | Precision @0.45 | PF @0.45 |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for variant in ("tech_only", "nlp_macro_only", "full_hybrid"):
            if variant not in report.catalyst_breakdown:
                continue
            cb = report.catalyst_breakdown[variant]
            pf_val = float(cb["profit_factor_at_045"])
            pf_str = "inf" if math.isinf(pf_val) else f"{pf_val:.3f}"
            lines.append(
                f"| `{variant}` | {cb['n_events']} | {cb['roc_auc_up']:.3f} | "
                f"{cb['n_trades_at_045']} | {cb['precision_at_045']:.2%} | {pf_str} |"
            )

    if report.llm_catalyst_breakdown:
        lines.append("")
        lines.append("## Qwen2.5-14B High-Impact Catalyst Breakdown (`llm_is_catalyst=1 & llm_materiality>=2`)")
        lines.append("")
        lines.append("| Variant | LLM Catalyst Events | ROC-AUC (UP) | Trades | Precision | PF |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for variant in ("tech_only", "nlp_macro_only", "full_hybrid"):
            if variant not in report.llm_catalyst_breakdown:
                continue
            lb = report.llm_catalyst_breakdown[variant]
            pf_val = float(lb["profit_factor"])
            pf_str = "inf" if math.isinf(pf_val) else f"{pf_val:.3f}"
            lines.append(
                f"| `{variant}` | {lb['n_events']} | {lb['roc_auc_up']:.3f} | "
                f"{lb['n_trades']} | {lb['precision']:.2%} | {pf_str} |"
            )

    if report.kap_module_breakdown:
        lines.append("")
        lines.append("## Independent KAP Analyzer Breakdown (Structured Bedelsiz/Bedelli/Yeni Is/Temettu/Geri Alim)")
        lines.append("")
        lines.append("| KAP Slice | Events | Base Rate | Target Hit Precision (`y=1`) | Lift vs Base | Trades | PF | Total Return |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in report.kap_module_breakdown:
            pf_val = float(row["profit_factor"])
            pf_str = "inf" if math.isinf(pf_val) else f"{pf_val:.3f}"
            lines.append(
                f"| {row['slice']} | {row['n_events']} | {row['base_rate']:.2%} | "
                f"**{row['target_precision']:.2%}** | {row['lift_pp']:+.2f} pp | "
                f"{row['n_trades']} | {pf_str} | {row['total_return']:.2%} |"
            )

    if report.sniper_confluence:
        lines.append("")
        lines.append("## 4-Layer Sniper Confluence Evaluation (Multi-Layer Bot Feed)")
        lines.append("")
        lines.append("| Sniper Layer | Events | Hit (+1.5%) | Lift (+1.5%) | Bot Hit (+1.0%) | Lift (+1.0%) | Trades | PF | Total Return |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in report.sniper_confluence:
            pf_val = float(row["profit_factor"])
            pf_str = "inf" if math.isinf(pf_val) else f"{pf_val:.3f}"
            lines.append(
                f"| {row['layer']} | {row['n_events']} | **{row['hit_15']:.2%}** | {row['lift_15_pp']:+.2f} pp | "
                f"**{row['hit_10']:.2%}** | {row['lift_10_pp']:+.2f} pp | "
                f"{row['n_trades']} | {pf_str} | {row['total_return']:.2%} |"
            )

    if report.super_consensus:
        lines.append("")
        lines.append("## Dual-Brain Super-Consensus Sniper Evaluation (Tech ∩ Hybrid ∩ Green XU100 ∩ Clean Start)")
        lines.append("")
        lines.append("| Super-Consensus Tier | Events | Target Hit (`y=1`) | Lift | Bot Hit (+1.0%) | Lift (+1.0%) | Trades | PF | Total Return |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in report.super_consensus:
            pf_val = float(row["profit_factor"])
            pf_str = "inf" if math.isinf(pf_val) else f"{pf_val:.3f}"
            lines.append(
                f"| {row['tier']} | {row['n_events']} | **{row['hit_y']:.2%}** | {row['lift_y_pp']:+.2f} pp | "
                f"**{row['hit_10']:.2%}** | {row['lift_10_pp']:+.2f} pp | "
                f"{row['n_trades']} | {pf_str} | {row['total_return']:.2%} |"
            )

    if report.stress_tests:
        lines.append("")
        lines.append("## Institutional Pre-Production Stress Tests (Leave-Top-3-Out / 36bps RT Cost / +5m Extra Latency)")
        lines.append("")
        lines.append("| Tier | Trades | Base PF / Ret | Leave-Top-3-Out PF / Ret | 36bps Cost PF / Ret | +5m Latency PF / Ret |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for row in report.stress_tests:
            def _fmt(pf_v: float, ret_v: float) -> str:
                ps = "inf" if math.isinf(float(pf_v)) else f"{float(pf_v):.3f}"
                return f"**{ps}** / {float(ret_v):+.2%}"

            lines.append(
                f"| {row['tier']} | {row['n_trades']} | "
                f"{_fmt(row['base_pf'], row['base_ret'])} | "
                f"{_fmt(row['no_top3_pf'], row['no_top3_ret'])} | "
                f"{_fmt(row['heavy_cost_pf'], row['heavy_cost_ret'])} | "
                f"{_fmt(row['latency_5m_pf'], row['latency_5m_ret'])} |"
            )

    if report.sc5_validation and "sc5" in report.sc5_validation:
        v = report.sc5_validation
        gb = v["green_base"]
        s5 = v["sc5"]
        lines.append("")
        lines.append("## Final Pre-Production Gate — `SC-5` Fold Stability & Green-XU100 Controlled Baseline")
        lines.append("")
        lines.append(
            f"**Profitable Folds (`PF > 1.0`):** `{v['profitable_folds']} / {v['active_folds']}` | "
            f"**Controlled Alpha vs Green XU100:** `{(s5['hit_10'] - gb['hit_10']) * 100.0:+.2f} pp` (+1.0% Hit), "
            f"`{(s5['avg_net_bps'] - gb['avg_net_bps']):+.1f} bps/trade`"
        )
        lines.append("")
        lines.append("| Cohort (Same Green XU100 Regime) | Events | Trades | Target Hit (`y=1`) | Bot Hit (+1.0%) | PF | Avg Net (bps) | Total Return |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for lbl, rec in (("Green XU100 All News (Controlled Base)", gb), ("SC-5 (Dual Top 5% + Green XU100)", s5)):
            pfs = "inf" if math.isinf(float(rec["profit_factor"])) else f"{float(rec['profit_factor']):.3f}"
            lines.append(
                f"| {lbl} | {rec['n_events']} | {rec['n_trades']} | **{rec['hit_y']:.2%}** | "
                f"**{rec['hit_10']:.2%}** | **{pfs}** | {rec['avg_net_bps']:+.1f} bps | {rec['total_return']:+.2%} |"
            )
        if v.get("folds"):
            lines.append("")
            lines.append("| Fold | Events | Trades | Target Hit (`y=1`) | Bot Hit (+1.0%) | PF | Total Return |")
            lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for fr in v["folds"]:
                pfs = "inf" if math.isinf(float(fr["profit_factor"])) else f"{float(fr['profit_factor']):.3f}"
                lines.append(
                    f"| Fold {fr['fold_id']} | {fr['n_events']} | {fr['n_trades']} | "
                    f"{fr['hit_y']:.2%} | {fr['hit_10']:.2%} | **{pfs}** | {fr['total_return']:+.2%} |"
                )

    if report.feature_importances and any(report.feature_importances.values()):
        lines.append("")
        lines.append("## Top-10 Feature Importances (Last Fold, Gain)")
        for variant in ("tech_only", "nlp_macro_only", "full_hybrid"):
            items = report.feature_importances.get(variant, [])
            if not items:
                continue
            lines.append("")
            lines.append(f"### `{variant}`")
            lines.append("| Feature | Gain | Share |")
            lines.append("| --- | ---: | ---: |")
            for item in items:
                lines.append(
                    f"| `{item['feature']}` | {item['importance']:.2f} | {item['share']:.1%} |"
                )

    lines.append("")
    return "\n".join(lines)


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        if math.isnan(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def save_ablation_report(report: AblationReport, output_dir: Path) -> tuple[Path, Path]:
    """Write ablation_report.json and ablation_report.md to output_dir."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "ablation_report.json"
    md_path = out_dir / "ablation_report.md"

    payload = _sanitize_for_json(
        {
            "gate_passed": report.gate_passed,
            "gate_reasons": report.gate_reasons,
            "results": {k: asdict(v) for k, v in report.results.items()},
            "feature_importances": report.feature_importances,
        }
    )
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(format_ablation_markdown(report), encoding="utf-8")
    return json_path, md_path
