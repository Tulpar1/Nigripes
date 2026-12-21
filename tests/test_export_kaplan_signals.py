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
