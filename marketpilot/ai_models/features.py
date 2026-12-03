"""Strictly causal feature engineering and chronological splitting utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd

from marketpilot.config import StrategyConfig
from marketpilot.indicators.technical import compute_indicators

FEATURE_COLUMNS: List[str] = [
    "ema_spread_9_21",
    "ema_spread_21_50",
    "rsi_norm",
    "macd_hist_norm",
    "atr_pct",
    "adx_norm",
    "di_diff",
    "bb_pct_b",
    "bb_width",
    "vwap_dist_pct",
    "vol_ratio",
    "ret_1",
    "ret_3",
    "ret_6",
    "realized_vol_10",
]


@dataclass(frozen=True)
class ChronologicalSplit:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


@dataclass(frozen=True)
class WalkForwardFold:
    fold_id: int
    train_idx: np.ndarray
    test_idx: np.ndarray


def build_causal_dataset(
    df: pd.DataFrame,
    horizon_bars: int = 4,
    strategy_cfg: StrategyConfig | None = None,
) -> pd.DataFrame:
    """Build strictly causal features at bar t and forward targets over t+1..t+horizon.

    Only closed-bar values <= t appear in FEATURE_COLUMNS. Forward target columns
    ('future_return', 'future_trend_up', 'future_realized_vol') are NaN on the
    last `horizon_bars` rows and must NEVER be fed as model inputs.
    """
    ind = compute_indicators(df, strategy_cfg)
    close = ind["close"].astype(float).replace(0.0, np.nan)

    feat = pd.DataFrame(index=ind.index)
    feat["timestamp"] = ind["timestamp"] if "timestamp" in ind.columns else pd.RangeIndex(len(ind))
    feat["close"] = close
    feat["ema_spread_9_21"] = (ind["ema_9"] - ind["ema_21"]) / close
    feat["ema_spread_21_50"] = (ind["ema_21"] - ind["ema_50"]) / close
    feat["rsi_norm"] = (ind["rsi"] - 50.0) / 50.0
    feat["macd_hist_norm"] = ind["macd_hist"] / close
    feat["atr_pct"] = ind["atr_pct"] / 100.0
    feat["adx_norm"] = ind["adx"] / 100.0
    feat["di_diff"] = (ind["plus_di"] - ind["minus_di"]) / 100.0
    feat["bb_pct_b"] = ind["bb_pct_b"]
    feat["bb_width"] = ind["bb_width"] / 100.0
    feat["vwap_dist_pct"] = (close - ind["vwap"]) / ind["vwap"].replace(0.0, np.nan)
    feat["vol_ratio"] = np.log1p(ind["volume_ratio"].clip(lower=0.0, upper=20.0))

    feat["ret_1"] = close.pct_change(1)
    feat["ret_3"] = close.pct_change(3)
    feat["ret_6"] = close.pct_change(6)
    bar_ret = close.pct_change(1)
    feat["realized_vol_10"] = bar_ret.rolling(10, min_periods=5).std(ddof=0)

    # Forward targets strictly from t+1..t+horizon
    future_close = close.shift(-horizon_bars)
    feat["future_return"] = (future_close - close) / close
    feat["future_trend_up"] = (feat["future_return"] > 0.0005).astype(float)
    feat.loc[feat["future_return"].isna(), "future_trend_up"] = np.nan

    # Forward realized volatility over next horizon_bars (shifted backwards from future)
    fwd_sq = []
    for k in range(1, horizon_bars + 1):
        fwd_sq.append(bar_ret.shift(-k))
    fwd_ret_matrix = pd.concat(fwd_sq, axis=1)
    feat["future_realized_vol"] = fwd_ret_matrix.std(axis=1, ddof=0)
    feat.loc[feat["future_return"].isna(), "future_realized_vol"] = np.nan

    return feat


def chronological_train_val_test_split(
    n_samples: int,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    purge_bars: int = 4,
) -> ChronologicalSplit:
    """Create strict chronological train/val/test indices with purge gaps to prevent leakage."""
    if n_samples < 30:
        raise ValueError(f"Need at least 30 samples for chronological split, got {n_samples}")

    train_end = int(n_samples * train_ratio)
    val_start = min(n_samples, train_end + purge_bars)
    val_end = min(n_samples, val_start + int(n_samples * val_ratio))
    test_start = min(n_samples, val_end + purge_bars)

    train_idx = np.arange(0, max(0, train_end))
    val_idx = np.arange(val_start, max(val_start, val_end))
    test_idx = np.arange(test_start, n_samples)

    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        raise ValueError(
            f"Purged split yielded empty partition (n={n_samples}, purge={purge_bars})."
        )
    return ChronologicalSplit(train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)


def walk_forward_splits(
    n_samples: int,
    n_splits: int = 3,
    min_train_size: int = 80,
    purge_bars: int = 4,
) -> List[WalkForwardFold]:
    """Generate expanding-window walk-forward folds with purge gap."""
    if n_samples <= min_train_size + purge_bars + n_splits * 10:
        raise ValueError("Insufficient samples for walk-forward validation.")

    remaining = n_samples - min_train_size - purge_bars
    fold_len = max(10, remaining // n_splits)
    folds: List[WalkForwardFold] = []

    for f in range(n_splits):
        train_end = min_train_size + f * fold_len
        test_start = train_end + purge_bars
        test_end = min(n_samples, test_start + fold_len) if f < n_splits - 1 else n_samples
        if test_start >= test_end:
            break
        folds.append(
            WalkForwardFold(
                fold_id=f + 1,
                train_idx=np.arange(0, train_end),
                test_idx=np.arange(test_start, test_end),
            )
        )
    return folds
