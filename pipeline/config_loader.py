"""Centralized YAML configuration loader and Pydantic v2 schemas."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field


class DataConfig(BaseModel):
    include_global_macro: bool = False
    ohlcv_interval: str = "5m"
    benchmark_ticker: str = "XU100"
    timezone_default: str = "Europe/Istanbul"


class NlpConfig(BaseModel):
    embed_model: str = "BAAI/bge-m3"
    batch_size: int = 64
    checkpoint_every_rows: int = 25000
    max_body_chars: int = 1000
    pos_prototypes: list[str] = Field(default_factory=list)
    neg_prototypes: list[str] = Field(default_factory=list)


class DedupConfig(BaseModel):
    dedup_window_hours: int = 24
    dedup_cosine_threshold: float = 0.85
    max_tickers_per_event: int = 3
    preserve_kap_source: bool = True


class RoutingConfig(BaseModel):
    overnight_regime: Literal["post_open_1005", "pre_open_0955"] = "post_open_1005"
    intraday_regime: Literal["immediate", "post_news_5m"] = "immediate"
    intraday_start: str = "10:05"
    intraday_end: str = "17:30"
    eod_cap_time: str = "17:55"
    zscore_window_days: int = 30
    zscore_min_periods_days: int = 7
    warmup_days: int = 30
    zscore_eps: float = 1e-6
    macro_windows_minutes: list[int] = Field(default_factory=lambda: [60, 240])
    atr_period: int = 14
    vol_anomaly_window: int = 20


class LabelingConfig(BaseModel):
    short_horizon_bars: int = 3
    mid_horizon_bars: int = 24
    tp_atr_mult: float = 1.5
    sl_atr_mult: float = 1.0
    min_barrier_pct: float = 0.008
    eod_cap_time: str = "17:55"
    label_mode: Literal["alpha", "absolute", "absolute_and_alpha", "mfe_up", "directional_up"] = "alpha"
    mfe_target_pct: float = 0.015
    intraday_mfe_target_pct: Optional[float] = None
    overnight_mfe_target_pct: Optional[float] = None
    mfe_max_adverse_pct: float = 0.025
    directional_min_ret: float = 0.005


class TrainingConfig(BaseModel):
    train_months: int = 18
    calib_months: int = 4
    test_months: int = 6
    step_months: int = 6
    embargo_hours: int = 24
    inner_cv_splits: int = 4
    logreg_c: float = 0.5
    pca_components: int = 0
    binary_up_target: bool = True
    lgbm_n_estimators: int = 120
    lgbm_learning_rate: float = 0.03
    lgbm_max_depth: int = 3
    lgbm_num_leaves: int = 7
    lgbm_min_child_samples: int = 30
    lgbm_colsample_bytree: float = 0.6
    lgbm_reg_alpha: float = 1.0
    lgbm_reg_lambda: float = 5.0
    calibration_method: Literal["sigmoid", "isotonic"] = "sigmoid"
    class_weight: Optional[str] = None
    exclude_routine_kap: bool = False
    train_on_catalysts_only: bool = False
    catalyst_only_channels: list[str] = Field(default_factory=list)
    compact_tech_features: bool = False
    drop_raw_macro_counts: bool = False
    use_catboost_ensemble: bool = False
    use_xgboost_ensemble: bool = False
    use_neural_text_stacker: bool = False
    use_return_sample_weights: bool = False
    random_state: int = 42


class BacktestConfig(BaseModel):
    one_way_cost_bps: int = 25
    min_confidence_tau: float = 0.65
    limit_lock_pct: float = 0.095
    allow_short: bool = False
    max_concurrent_positions: int = 5
    pessimistic_same_bar_sl: bool = True
    min_profit_factor_gate: float = 1.25


class PipelineConfig(BaseModel):
    data: DataConfig = Field(default_factory=DataConfig)
    nlp: NlpConfig = Field(default_factory=NlpConfig)
    dedup: DedupConfig = Field(default_factory=DedupConfig)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    labeling: LabelingConfig = Field(default_factory=LabelingConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)


def load_config(path: Path) -> PipelineConfig:
    """Load and validate pipeline configuration from a YAML file."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return PipelineConfig.model_validate(raw)
