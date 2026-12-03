"""Tests for AI/ML causal features, anti-leakage splits, and zero-lookahead backtesting."""

from __future__ import annotations

from datetime import datetime

import numpy as np

from marketpilot.ai_models.features import (
    FEATURE_COLUMNS,
    build_causal_dataset,
    chronological_train_val_test_split,
    walk_forward_splits,
)
from marketpilot.ai_models.regime_ml import MarketMLSuite
from marketpilot.backtesting.engine import BacktestEngine
from marketpilot.config import load_config
from marketpilot.data.demo_data import DemoMarketDataAdapter
from marketpilot.utils.time_utils import IST


def test_features_have_zero_lookahead_leakage():
    demo = DemoMarketDataAdapter(seed=11, reference_time=datetime(2026, 12, 2, 15, 0, tzinfo=IST))
    df_orig = demo.fetch_ohlcv("BTCINR", "15m", limit=240)
    df_mutated = df_orig.copy()

    # Wildly mutate all bars strictly after index 150
    df_mutated.loc[151:, ["open", "high", "low", "close"]] *= 2.5
    df_mutated.loc[151:, "volume"] *= 10.0

    feat_orig = build_causal_dataset(df_orig, horizon_bars=4)
    feat_mut = build_causal_dataset(df_mutated, horizon_bars=4)

    # All input features at <= 150 must match identically
    np.testing.assert_allclose(
        feat_orig.loc[:150, FEATURE_COLUMNS].to_numpy(),
        feat_mut.loc[:150, FEATURE_COLUMNS].to_numpy(),
        equal_nan=True,
    )


def test_chronological_and_walk_forward_splits_enforce_purge_gaps():
    split = chronological_train_val_test_split(300, train_ratio=0.6, val_ratio=0.2, purge_bars=5)
    assert split.train_idx[-1] + 5 <= split.val_idx[0]
    assert split.val_idx[-1] + 5 <= split.test_idx[0]
    assert len(set(split.train_idx) & set(split.val_idx)) == 0
    assert len(set(split.val_idx) & set(split.test_idx)) == 0

    folds = walk_forward_splits(300, n_splits=3, min_train_size=100, purge_bars=5)
    assert len(folds) == 3
    for fold in folds:
        assert fold.train_idx[-1] + 5 <= fold.test_idx[0]


def test_ml_suite_runs_and_falls_back_cleanly():
    cfg = load_config()
    demo = DemoMarketDataAdapter(seed=42, reference_time=datetime(2026, 12, 2, 15, 0, tzinfo=IST))
    df = demo.fetch_ohlcv("BTCINR", "15m", limit=260)

    suite = MarketMLSuite(cfg.ml, cfg.strategy)
    assessment = suite.assess_current_state(df)
    assert assessment.regime_label in {
        "TRENDING_UP",
        "TRENDING_DOWN",
        "MEAN_REVERTING",
        "HIGH_VOLATILITY",
    }
    assert "NOT reliable predictors" in assessment.disclaimer

    wf = suite.evaluate_walk_forward(df)
    assert wf["status"] in {"VALIDATED", "NUMPY_BASELINE_ONLY", "INSUFFICIENT_DATA"}

    # Short series triggers safe heuristic fallback without throwing
    short_assessment = suite.assess_current_state(df.tail(40).reset_index(drop=True))
    assert short_assessment.model_backend == "HEURISTIC_FALLBACK"


def test_backtest_engine_prevents_lookahead_and_computes_metrics():
    cfg = load_config()
    demo = DemoMarketDataAdapter(seed=42, reference_time=datetime(2026, 12, 2, 15, 0, tzinfo=IST))
    df = demo.fetch_ohlcv("BTCINR", "15m", limit=320)

    bt = BacktestEngine(cfg)
    res_full = bt.run("BTCINR", df, initial_capital_inr=25000.0, min_confidence=50.0, min_confirming_factors=3)
    assert res_full.initial_capital_inr == 25000.0
    assert len(res_full.equity_curve) > 0

    # Mutate future tail after bar 200; any trades entered on or before bar 199 must remain identical
    df_mut = df.copy()
    df_mut.loc[200:, ["open", "high", "low", "close"]] *= 1.5
    res_mut = bt.run("BTCINR", df_mut, initial_capital_inr=25000.0, min_confidence=50.0, min_confirming_factors=3)

    cutoff_ts = df.loc[199, "timestamp"]
    early_full = [(t.entry_timestamp, t.entry_price, t.direction) for t in res_full.trades if t.entry_timestamp <= cutoff_ts]
    early_mut = [(t.entry_timestamp, t.entry_price, t.direction) for t in res_mut.trades if t.entry_timestamp <= cutoff_ts]
    assert early_full == early_mut
