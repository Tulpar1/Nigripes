"""Tests for 3-way purge+embargo walk-forward training, OOF L2 text stacking, and calibration."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from pipeline.config_loader import TrainingConfig


def _get_train_module():
    return importlib.import_module("pipeline.04_train_wf")


def _make_synthetic_labeled_df(
    n_rows: int = 240,
    start_date: str = "2022-01-03",
    freq_days: int = 4,
    emb_dim: int = 16,
    seed: int = 42,
) -> pd.DataFrame:
    """Build a synthetic multi-year labeled DataFrame with clear signal and realistic columns."""
    rng = np.random.default_rng(seed)
    base_ts = pd.date_range(start=start_date, periods=n_rows, freq=f"{freq_days}D", tz="UTC")
    # Shift to market hours (08:00 UTC = 11:00 Istanbul)
    entry_ts = (base_ts + pd.Timedelta(hours=8)).as_unit("ns")
    label_end_ts = (entry_ts + pd.Timedelta(hours=2)).as_unit("ns")

    # Latent signal drives both features and labels so LightGBM / stacker can learn cleanly
    latent = rng.normal(0.0, 1.0, size=n_rows)
    y = np.where(latent > 0.45, 1, np.where(latent < -0.45, -1, 0)).astype(np.int8)

    # Embeddings correlated with latent in first 4 dims
    emb_matrix = rng.normal(0.0, 0.5, size=(n_rows, emb_dim)).astype(np.float32)
    emb_matrix[:, 0] += (latent * 1.2).astype(np.float32)
    emb_matrix[:, 1] -= (latent * 0.8).astype(np.float32)
    norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
    emb_matrix = emb_matrix / np.maximum(norms, 1e-6)

    tickers = np.where(np.arange(n_rows) % 2 == 0, "THYAO", "ASELS")
    sources = np.where(np.arange(n_rows) % 3 == 0, "kap", "reuters")
    disc_classes = np.where(sources == "kap", "ODA", "NEWS")

    df = pd.DataFrame(
        {
            "ticker": tickers,
            "entry_ts": entry_ts,
            "entry_price": np.full(n_rows, 100.0, dtype=np.float32),
            "tp_pct": np.full(n_rows, 0.015, dtype=np.float32),
            "sl_pct": np.full(n_rows, 0.010, dtype=np.float32),
            "prev_close": np.full(n_rows, 99.0, dtype=np.float32),
            "label_end_ts_short": label_end_ts,
            "label_end_ts_mid": (entry_ts + pd.Timedelta(hours=4)).as_unit("ns"),
            "y_short": y,
            "y_mid": y,
            "embedding": [row for row in emb_matrix],
            # Technical features
            "ret_15m": (0.002 * latent + rng.normal(0, 0.005, n_rows)).astype(np.float32),
            "ret_1h": (0.004 * latent + rng.normal(0, 0.008, n_rows)).astype(np.float32),
            "ret_1d": (0.008 * latent + rng.normal(0, 0.015, n_rows)).astype(np.float32),
            "vol_anomaly_20": np.abs(rng.normal(1.0, 0.3, n_rows)).astype(np.float32),
            "atr_14": np.full(n_rows, 1.2, dtype=np.float32),
            "atr_pct": np.full(n_rows, 0.012, dtype=np.float32),
            "rel_strength_15m": (0.001 * latent + rng.normal(0, 0.003, n_rows)).astype(np.float32),
            "rel_strength_1h": (0.002 * latent + rng.normal(0, 0.004, n_rows)).astype(np.float32),
            # NLP + Macro features
            "zs_fin_pos": (0.5 + 0.2 * latent + rng.normal(0, 0.1, n_rows)).astype(np.float32),
            "zs_fin_neg": (0.5 - 0.2 * latent + rng.normal(0, 0.1, n_rows)).astype(np.float32),
            "zs_fin_diff": (0.4 * latent + rng.normal(0, 0.1, n_rows)).astype(np.float32),
            "source": sources,
            "disclosureClass": disc_classes,
            "ticker_count": np.ones(n_rows, dtype=np.int32),
            "tr_macro_60m_z": rng.normal(0.0, 1.0, n_rows).astype(np.float32),
            "tr_macro_240m_z": rng.normal(0.0, 1.0, n_rows).astype(np.float32),
        }
    )
    return df


def test_wf_purge_embargo_hours_and_oof_no_leak(tmp_path: Path):
    """Verify label_end_ts purge, 24h embargo, FrozenEstimator/prefit calibration, and zero leak."""
    mod = _get_train_module()
    cfg = TrainingConfig(
        train_months=12,
        calib_months=4,
        test_months=4,
        step_months=4,
        embargo_hours=24,
        inner_cv_splits=4,
        logreg_c=0.5,
        pca_components=6,
        calibration_method="sigmoid",
        class_weight=None,
        random_state=42,
    )

    df = _make_synthetic_labeled_df(n_rows=260, start_date="2022-01-03", freq_days=4, emb_dim=16)

    # Inject a deliberate long-horizon train row whose label_end_ts crosses into calib_start
    # First fold train_end is roughly 2023-01-03; find a row just before it and stretch its label_end_ts by 10 days.
    first_ts = df["entry_ts"].min()
    expected_train_end = first_ts + pd.DateOffset(months=cfg.train_months)
    boundary_candidates = df.index[df["entry_ts"] <= expected_train_end]
    leak_train_idx = int(boundary_candidates[-1])
    df.loc[leak_train_idx, "label_end_ts_short"] = (
        expected_train_end + pd.Timedelta(days=10)
    )

    # Also stretch a calib boundary row into test_start
    expected_calib_start = expected_train_end + pd.Timedelta(hours=cfg.embargo_hours)
    expected_calib_end = expected_calib_start + pd.DateOffset(months=cfg.calib_months)
    calib_candidates = df.index[
        (df["entry_ts"] >= expected_calib_start) & (df["entry_ts"] <= expected_calib_end)
    ]
    leak_calib_idx = int(calib_candidates[-1])
    df.loc[leak_calib_idx, "label_end_ts_short"] = (
        expected_calib_end + pd.Timedelta(days=10)
    )

    folds = mod.generate_walk_forward_splits(
        df["entry_ts"], df["label_end_ts_short"], cfg
    )
    assert len(folds) >= 2

    fold0 = folds[0]
    # (a) Boundary rows whose label_end_ts crosses calib_start / test_start MUST be purged
    assert leak_train_idx not in set(fold0.train_idx.tolist())
    assert leak_calib_idx not in set(fold0.calib_idx.tolist())

    for fold in folds:
        calib_start = fold.train_end_ts + pd.Timedelta(hours=cfg.embargo_hours)
        test_start = fold.calib_end_ts + pd.Timedelta(hours=cfg.embargo_hours)

        # (b) Time-based 24h embargo strictly enforced
        assert calib_start - fold.train_end_ts >= pd.Timedelta(hours=24)
        assert test_start - fold.calib_end_ts >= pd.Timedelta(hours=24)

        # Every train row must have entry_ts <= train_end_ts AND label_end_ts < calib_start
        train_ts = df.iloc[fold.train_idx]["entry_ts"]
        train_end = df.iloc[fold.train_idx]["label_end_ts_short"]
        assert (train_ts <= fold.train_end_ts).all()
        assert (train_end < calib_start).all()

        # Every calib row must have calib_start <= entry_ts <= calib_end_ts AND label_end_ts < test_start
        calib_ts = df.iloc[fold.calib_idx]["entry_ts"]
        calib_end = df.iloc[fold.calib_idx]["label_end_ts_short"]
        assert (calib_ts >= calib_start).all()
        assert (calib_ts <= fold.calib_end_ts).all()
        assert (calib_end < test_start).all()

        # Every test row must have test_start <= entry_ts <= test_end_ts
        test_ts = df.iloc[fold.test_idx]["entry_ts"]
        assert (test_ts >= test_start).all()
        assert (test_ts <= fold.test_end_ts).all()

        # Disjoint indices
        assert set(fold.train_idx).isdisjoint(set(fold.calib_idx))
        assert set(fold.train_idx).isdisjoint(set(fold.test_idx))
        assert set(fold.calib_idx).isdisjoint(set(fold.test_idx))

    # (c) Calibration via FrozenEstimator (or cv="prefit" fallback) works & sums to 1.0
    # Including edge case where calib slice only has 2 of 3 classes {-1, 1}
    rng = np.random.default_rng(7)
    X_tr = rng.normal(size=(60, 4))
    y_tr = np.array([-1, 0, 1] * 20)
    base_clf = LogisticRegression(C=1.0, max_iter=500).fit(X_tr, y_tr)
    X_cal = rng.normal(size=(20, 4))
    y_cal_two_class = np.array([-1, 1] * 10)  # missing class 0 on purpose
    cal_model = mod.fit_calibrate_classifier(base_clf, X_cal, y_cal_two_class, method="sigmoid")
    probs = mod.predict_aligned_proba(cal_model, X_cal)
    assert probs.shape == (20, 3)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    # (d) Full ablation suite runs without leaking test data into PCA / L2 text stacker
    results_a = mod.train_ablation_suite(
        df=df,
        target_col="y_short",
        label_end_col="label_end_ts_short",
        cfg=cfg,
    )
    assert set(results_a.keys()) == {"tech_only", "nlp_macro_only", "full_hybrid"}

    for variant, wf_res in results_a.items():
        oof = wf_res.oof_df
        assert len(oof) > 0
        expected_cols = {
            "row_idx",
            "fold_id",
            "ticker",
            "entry_ts",
            "entry_price",
            "tp_pct",
            "sl_pct",
            "prev_close",
            "y_true",
            "p_down",
            "p_neutral",
            "p_up",
        }
        assert expected_cols.issubset(set(oof.columns))
        prob_sum = oof["p_down"] + oof["p_neutral"] + oof["p_up"]
        assert np.allclose(prob_sum.to_numpy(), 1.0, atol=1e-5)

    # Verify strict feature isolation across ablation variants
    tech_feats = set(results_a["tech_only"].final_bundle["feature_names"])
    nlp_feats = set(results_a["nlp_macro_only"].final_bundle["feature_names"])
    full_feats = set(results_a["full_hybrid"].final_bundle["feature_names"])
    assert tech_feats.isdisjoint(nlp_feats)
    assert full_feats == (tech_feats | nlp_feats)
    assert not any(f.startswith(("zs_fin_", "pca_", "text_p_", "tr_macro_")) for f in tech_feats)
    assert not any(f.startswith(("ret_", "vol_anomaly_", "atr_", "rel_strength_")) for f in nlp_feats)

    # No-leak check: corrupting Test embeddings in fold 0 must NOT change fold 0's fitted PCA or stacker
    # nor change predictions on untouched test rows!
    df_perturbed = df.copy()
    fold0_test_rows = fold0.test_idx
    last_test_row = int(fold0_test_rows[-1])
    df_perturbed.at[last_test_row, "embedding"] = np.full(16, 999.0, dtype=np.float32)

    results_b = mod.train_ablation_suite(
        df=df_perturbed,
        target_col="y_short",
        label_end_col="label_end_ts_short",
        cfg=cfg,
    )
    oof_a_f0 = results_a["nlp_macro_only"].oof_df
    oof_b_f0 = results_b["nlp_macro_only"].oof_df
    untouched_mask_a = (oof_a_f0["fold_id"] == 0) & (oof_a_f0["row_idx"] != last_test_row)
    untouched_mask_b = (oof_b_f0["fold_id"] == 0) & (oof_b_f0["row_idx"] != last_test_row)
    assert np.allclose(
        oof_a_f0.loc[untouched_mask_a, ["p_down", "p_neutral", "p_up"]].to_numpy(),
        oof_b_f0.loc[untouched_mask_b, ["p_down", "p_neutral", "p_up"]].to_numpy(),
        atol=1e-6,
    )

    # Save & reload artifacts round-trip via joblib
    saved_path = mod.save_artifacts(results_a["full_hybrid"].final_bundle, tmp_path / "bundle.joblib")
    loaded_bundle = mod.load_artifacts(saved_path)
    assert loaded_bundle["feature_names"] == results_a["full_hybrid"].final_bundle["feature_names"]


def test_train_ablation_suite_sorts_chronologically_and_no_boundary_double_count():
    """Verify shuffled/ticker-sorted input produces identical leak-free OOF and no duplicate test rows."""
    mod = _get_train_module()
    cfg = TrainingConfig(
        train_months=12,
        calib_months=4,
        test_months=4,
        step_months=4,
        embargo_hours=24,
        inner_cv_splits=4,
        logreg_c=0.5,
        pca_components=6,
        calibration_method="sigmoid",
        class_weight=None,
        random_state=42,
    )

    df_chrono = _make_synthetic_labeled_df(n_rows=260, start_date="2022-01-03", freq_days=4, emb_dim=16)
    # Ticker-sorted (non-chronological!) copy
    df_ticker_sorted = df_chrono.sort_values(["ticker", "entry_ts"], ascending=[True, False]).reset_index(drop=True)

    res_chrono = mod.train_ablation_suite(df_chrono, "y_short", "label_end_ts_short", cfg)
    res_shuffled = mod.train_ablation_suite(df_ticker_sorted, "y_short", "label_end_ts_short", cfg)

    for variant in ("tech_only", "nlp_macro_only", "full_hybrid"):
        oof_c = res_chrono[variant].oof_df
        oof_s = res_shuffled[variant].oof_df
        assert len(oof_c) == len(oof_s) > 0
        # No row should ever be double-counted across consecutive folds
        assert oof_c["row_idx"].is_unique
        assert np.allclose(
            oof_c[["p_down", "p_neutral", "p_up"]].to_numpy(),
            oof_s[["p_down", "p_neutral", "p_up"]].to_numpy(),
            atol=1e-6,
        )


def test_csharp_portable_one_hot_platt_and_bundle_export(tmp_path):
    """Verify pure float32 One-Hot features, exact C# scalar Platt math, and model_bundle.json export."""
    import json

    mod = _get_train_module()
    cfg = TrainingConfig(
        train_months=12,
        calib_months=4,
        test_months=4,
        step_months=4,
        embargo_hours=24,
        inner_cv_splits=4,
        logreg_c=0.5,
        pca_components=6,
        calibration_method="sigmoid",
        class_weight=None,
        random_state=42,
    )

    df = _make_synthetic_labeled_df(n_rows=220, start_date="2022-01-03", freq_days=4, emb_dim=16)
    res = mod.train_ablation_suite(df, "y_short", "label_end_ts_short", cfg)
    bundle = res["full_hybrid"].final_bundle

    # 1. No raw categorical columns — only pure float32 One-Hot columns (oh_source_*, oh_disclosureClass_*)
    fnames = bundle["feature_names"]
    assert "source" not in fnames
    assert "disclosureClass" not in fnames
    assert any(f.startswith("oh_source_") for f in fnames)
    assert any(f.startswith("oh_disclosureClass_") for f in fnames)
    assert "oh_source___OTHER__" in fnames

    # 2. Verify ScalarPlattCalibrator matches the exact 3-line C# formula bit-for-bit
    cal = bundle["calibrator"]
    assert isinstance(cal, mod.ScalarPlattCalibrator)
    X_sample = np.zeros((3, len(fnames)), dtype=np.float32)
    X_sample_df = pd.DataFrame(X_sample, columns=fnames)
    py_probs = cal.predict_proba(X_sample_df)

    raw_probs = mod.predict_aligned_proba(bundle["model"], X_sample_df)
    raw_clip = np.clip(raw_probs, 1e-6, 1.0 - 1e-6)
    raw_logits = np.log(raw_clip / (1.0 - raw_clip))
    a = np.asarray(bundle["platt_a"], dtype=np.float64)
    b = np.asarray(bundle["platt_b"], dtype=np.float64)
    cs_unnorm = 1.0 / (1.0 + np.exp(a * raw_logits + b))
    cs_probs = cs_unnorm / cs_unnorm.sum(axis=1, keepdims=True)
    assert np.allclose(py_probs, cs_probs, atol=1e-7)

    # 3. Export model_bundle.json and validate all C# matrix weights
    exported = mod.export_csharp_bundle(
        bundle,
        output_dir=tmp_path / "csharp_export",
        pos_proto_vec=np.ones(16, dtype=np.float32),
        neg_proto_vec=-np.ones(16, dtype=np.float32),
        embed_model="intfloat/multilingual-e5-small",
        export_onnx=False,
    )
    payload = json.loads(exported["model_bundle_json"].read_text(encoding="utf-8"))
    assert payload["num_features"] == len(fnames)
    assert payload["classes"] == [-1, 0, 1]
    assert len(payload["platt_a"]) == 3
    assert len(payload["platt_b"]) == 3
    assert len(payload["pca_mean"]) == 16
    assert len(payload["pca_components"]) == 6
    assert len(payload["logreg_coef"]) > 0
    assert len(payload["pos_proto_vec"]) == 16
    assert payload["embed_model"] == "intfloat/multilingual-e5-small"


def test_platt_monotonicity_guard_and_exclude_routine_kap():
    """Verify Platt calibration never inverts ranking and exclude_routine_kap drops ODA_GENEL/DIGER_KAP."""
    mod = _get_train_module()

    # 1. Monotonicity guard: deliberately anti-correlated calibration labels must NOT flip platt_a > 0
    class _LinearDummy:
        classes_ = np.array([0, 1], dtype=np.int64)

        def predict_proba(self, X):
            p1 = np.clip(X[:, 0], 0.05, 0.95)
            return np.column_stack([1.0 - p1, p1])

    X_cal = np.linspace(0.1, 0.9, 40).reshape(-1, 1)
    y_cal_inverted = np.where(X_cal[:, 0] < 0.5, 1, 0).astype(np.int64)
    cal = mod.fit_calibrate_classifier(_LinearDummy(), X_cal, y_cal_inverted)
    # In C# formula 1/(1+exp(a*logit+b)), monotone increasing requires a < 0 (identity fallback a=-1.0)
    assert all(a < 0.0 for a in cal.platt_a)
    assert cal.platt_a[2] == pytest.approx(-1.0)
    assert cal.platt_b[2] == pytest.approx(0.0)

    # 2. exclude_routine_kap filters out ODA_GENEL and DIGER_KAP before training/OOF
    df = _make_synthetic_labeled_df(n_rows=260, start_date="2022-01-03", freq_days=4, emb_dim=16)
    classes = np.array(["YENI_IS", "ODA_GENEL", "DIGER_KAP", "NON_KAP"])
    df["disclosureClass"] = classes[np.arange(len(df)) % len(classes)]

    cfg = TrainingConfig(
        train_months=12,
        calib_months=4,
        test_months=4,
        step_months=4,
        embargo_hours=24,
        inner_cv_splits=3,
        logreg_c=0.02,
        pca_components=0,
        exclude_routine_kap=True,
        random_state=42,
    )
    res = mod.train_ablation_suite(df, "y_short", "label_end_ts_short", cfg)
    oof = res["full_hybrid"].oof_df
    assert len(oof) > 0
    assert not oof["disclosureClass"].isin({"ODA_GENEL", "DIGER_KAP"}).any()
    assert set(oof["disclosureClass"].unique()).issubset({"YENI_IS", "NON_KAP"})



