from __future__ import annotations

import importlib
import pandas as pd


def test_build_kaplan_oof_signals_causal_and_playbook_parity() -> None:
    m06 = importlib.import_module("pipeline.06_export_production")

    # 25 chronological rows: first 20 are warmup, rows 20..24 test each Playbook rule
    ts = pd.date_range("2026-01-01 07:05:00", periods=25, freq="D", tz="UTC")
    p_up = [0.30 + 0.01 * i for i in range(20)] + [
        0.99,  # row 20: Dual Top5 + Green XU100 -> Code 1 (OvernightSniperSc5)
        0.99,  # row 21: Dual Top5 + Bedelli > 0 -> Code 5 (HardVeto overrides Code 1)
        0.99,  # row 22: Dual Top5 + Red XU100   -> Code 3 (Neutral)
        0.05,  # row 23: Bottom 5% p_up          -> Code 5 (HardVeto)
        0.40,  # row 24: Middle p_up             -> Code 3 (Neutral)
    ]
    tech_p_up = [0.30 + 0.01 * i for i in range(20)] + [0.99, 0.99, 0.99, 0.40, 0.40]

    hybrid_oof = pd.DataFrame(
        {
            "row_idx": list(range(25)),
            "fold_id": [0] * 25,
            "ticker": ["THYAO"] * 25,
            "entry_ts": ts,
            "p_up": p_up,
            "p_down": [0.1] * 25,
            "p_neutral": [0.2] * 25,
            "p_up_std": [0.02] * 25,
            "kap_signal_score": [0.0] * 25,
            "kap_bedelli_pct": [0.0] * 21 + [0.50, 0.0, 0.0, 0.0],
            "bench_ret_1d": [0.01] * 22 + [-0.01, 0.01, 0.01],
            "bench_ret_1h": [0.005] * 25,
            "news_bar_ret": [0.004] * 25,
            "ret_5d": [0.02] * 25,
            "disclosureClass": ["YENI_IS"] * 25,
            "y_true": [1] * 25,
        }
    )
    tech_oof = pd.DataFrame(
        {
            "row_idx": list(range(25)),
            "fold_id": [0] * 25,
            "p_up": tech_p_up,
        }
    )

    out = m06.build_kaplan_oof_signals_df("overnight_mid", hybrid_oof, tech_oof, min_warmup_rows=20)
    assert len(out) == 25
    assert out.loc[20, "playbook_code"] == 1
    assert out.loc[21, "playbook_code"] == 5
    assert out.loc[22, "playbook_code"] == 3
    assert out.loc[23, "playbook_code"] == 5
    assert out.loc[24, "playbook_code"] == 3
    assert out.loc[20, "entry_ts_utc"].endswith("Z")
    assert out.loc[20, "entry_ts_ist"].startswith("2026-01-21 10:05:00")

    # Intraday channel should map veto -> 4 and Dual Top10 + Green XU100 + positive bar + ret_5d<0.08 -> 2
    out_intra = m06.build_kaplan_oof_signals_df("intraday_mid", hybrid_oof, tech_oof, min_warmup_rows=20)
    assert out_intra.loc[20, "playbook_code"] == 2
    assert out_intra.loc[21, "playbook_code"] == 4
    assert out_intra.loc[23, "playbook_code"] == 4


def test_attach_multiday_swing_labels() -> None:
    m03 = importlib.import_module("pipeline.03_labeling")

    days = pd.date_range("2026-01-05 07:05:00", periods=7, freq="B", tz="UTC")
    rows = []
    # THYAO rallies +6% over 5 days while XU100 is flat -> y_swing_5d=1, y_crash_5d=0
    # GARAN drops -5% over 5 days while XU100 is flat -> y_swing_5d=-1, y_crash_5d=1
    for i, d in enumerate(days):
        rows.append({"ticker": "XU100", "timestamp": d, "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0})
        rows.append({"ticker": "THYAO", "timestamp": d, "open": 100.0 + i, "high": 101.0 + i, "low": 99.5 + i, "close": 101.0 + i})
        rows.append({"ticker": "GARAN", "timestamp": d, "open": 100.0 - i, "high": 100.2 - i, "low": 99.0 - i, "close": 99.0 - i})
    ohlcv = pd.DataFrame(rows)

    labeled = pd.DataFrame(
        {
            "ticker": ["THYAO", "GARAN"],
            "entry_ts": [days[0], days[0]],
            "entry_price": [100.0, 100.0],
            "bench_entry_price": [100.0, 100.0],
        }
    )

    res = m03.attach_multiday_swing_labels(labeled, ohlcv, swing_days=5)
    assert int(res.loc[0, "y_swing_5d"]) == 1
    assert int(res.loc[0, "y_crash_5d"]) == 0
    assert int(res.loc[1, "y_swing_5d"]) == -1
    assert int(res.loc[1, "y_crash_5d"]) == 1
    assert res.loc[0, "label_end_ts_5d"] > res.loc[0, "entry_ts"]

