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


_HIGH_IMPACT_KAP_CLASSES = frozenset(
    {"YENI_IS", "FINANSAL_RAPOR", "TEMETTU", "SERMAYE"}
)


@dataclass
class AblationReport:
    results: dict[str, BacktestMetrics]
    gate_passed: bool
    gate_reasons: list[str]
    threshold_sweep: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    catalyst_breakdown: dict[str, dict[str, Any]] = field(default_factory=dict)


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


def simulate_head_backtest(
    oof_df: pd.DataFrame,
    ohlcv_df: pd.DataFrame,
    horizon_bars: int,
    cfg: BacktestConfig,
    eod_cap_time: str = "17:55",
    tz_name: str = "Europe/Istanbul",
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

    # Index OHLCV by ticker for fast chronological scanning
    ohlcv_work = ohlcv_df.copy()
    ohlcv_work["timestamp"] = _ensure_utc_ns(ohlcv_work["timestamp"])
    ohlcv_work = ohlcv_work.sort_values(["ticker", "timestamp"], kind="mergesort")

    ticker_bars: dict[str, dict[str, np.ndarray]] = {}
    eod_cap_sec = _parse_hhmm_seconds(eod_cap_time)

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
            "high": grp["high"].to_numpy(dtype=np.float64),
            "low": grp["low"].to_numpy(dtype=np.float64),
            "close": grp["close"].to_numpy(dtype=np.float64),
        }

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
    )
    return metrics, trades_df


def run_ablation_backtest(
    ablation_results: dict[str, Any],
    ohlcv_df: pd.DataFrame,
    horizon_bars: int,
    cfg: BacktestConfig,
    eod_cap_time: str = "17:55",
    sweep_taus: tuple[float, ...] = (0.35, 0.40, 0.45, 0.50, 0.55, 0.65),
) -> AblationReport:
    """Run pessimistic backtest on all 3 ablation baselines, threshold sweep, and Go/No-Go gate."""
    metrics_by_variant: dict[str, BacktestMetrics] = {}
    sweep_by_variant: dict[str, list[dict[str, Any]]] = {}
    catalyst_by_variant: dict[str, dict[str, Any]] = {}
    tau_grid = sorted(set(float(t) for t in sweep_taus) | {float(cfg.min_confidence_tau)})

    for variant in ("tech_only", "nlp_macro_only", "full_hybrid"):
        wf_res = ablation_results[variant]
        metrics, _trades = simulate_head_backtest(
            oof_df=wf_res.oof_df,
            ohlcv_df=ohlcv_df,
            horizon_bars=horizon_bars,
            cfg=cfg,
            eod_cap_time=eod_cap_time,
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
            )
            catalyst_by_variant[variant] = {
                "n_events": int(len(cat_df)),
                "roc_auc_up": cat_m.roc_auc_up,
                "n_trades_at_045": cat_m.n_trades,
                "precision_at_045": cat_m.precision,
                "profit_factor_at_045": cat_m.profit_factor,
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

    return AblationReport(
        results=metrics_by_variant,
        gate_passed=bool(cond1 and cond2 and cond3),
        gate_reasons=reasons,
        threshold_sweep=sweep_by_variant,
        catalyst_breakdown=catalyst_by_variant,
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
        }
    )
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(format_ablation_markdown(report), encoding="utf-8")
    return json_path, md_path
