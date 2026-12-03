"""Extensible AI/ML module: regime, trend, volatility, signal quality, & pattern matching.

Strict design safeguards:
- Uses chronological train/val/test and walk-forward validation with purge gaps.
- Never uses future bars in features (no data leakage).
- Gracefully falls back when scikit-learn or sufficient history is unavailable.
- Never claims ML models guarantee profitable market prediction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from marketpilot.ai_models.features import (
    FEATURE_COLUMNS,
    build_causal_dataset,
    chronological_train_val_test_split,
    walk_forward_splits,
)
from marketpilot.config import MLConfig, StrategyConfig

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    SKLEARN_AVAILABLE = True
except ImportError:  # pragma: no cover
    SKLEARN_AVAILABLE = False


@dataclass
class PatternMatchSummary:
    similar_bars_found: int
    historical_up_rate: float
    median_forward_return_pct: float
    note: str


@dataclass
class MLAssessment:
    regime_label: str
    trend_up_score: Optional[float]
    forecast_volatility_pct: Optional[float]
    signal_quality_score: Optional[float]
    pattern_summary: Optional[PatternMatchSummary]
    walk_forward_accuracy: Optional[float]
    volatility_mae_pct: Optional[float]
    model_backend: str
    disclaimer: str = (
        "ML outputs summarize historical patterns & regime statistics with walk-forward testing; "
        "they are NOT reliable predictors of future returns."
    )
    diagnostics: Dict[str, Any] = field(default_factory=dict)


class MarketMLSuite:
    """Modular ML research suite with walk-forward evaluation and safe fallbacks."""

    def __init__(
        self, ml_config: Optional[MLConfig] = None, strategy_config: Optional[StrategyConfig] = None
    ) -> None:
        self.ml_config = ml_config or MLConfig()
        self.strategy_config = strategy_config or StrategyConfig()

    @staticmethod
    def classify_regime_from_row(row: pd.Series) -> str:
        adx = float(row.get("adx_norm", 0.0)) * 100.0
        atr_pct = float(row.get("atr_pct", 0.0)) * 100.0
        ema_spread = float(row.get("ema_spread_9_21", 0.0))
        if atr_pct >= 1.6 and adx < 22.0:
            return "HIGH_VOLATILITY"
        if adx >= 22.0 and ema_spread > 0.0005:
            return "TRENDING_UP"
        if adx >= 22.0 and ema_spread < -0.0005:
            return "TRENDING_DOWN"
        return "MEAN_REVERTING"

    @staticmethod
    def find_historical_patterns(
        feat_df: pd.DataFrame,
        horizon_bars: int = 4,
        top_k: int = 12,
    ) -> Optional[PatternMatchSummary]:
        """Compare latest causal feature vector against strictly past completed patterns."""
        usable = feat_df.iloc[:-horizon_bars].dropna(
            subset=FEATURE_COLUMNS + ["future_return"]
        )
        latest_row = feat_df.iloc[-1]
        if len(usable) < max(20, top_k) or latest_row[FEATURE_COLUMNS].isna().any():
            return None

        hist_x = usable[FEATURE_COLUMNS].to_numpy(dtype=float)
        cur_x = latest_row[FEATURE_COLUMNS].to_numpy(dtype=float)

        # Standardize using strictly historical mean/std (excluding current bar)
        mu = np.mean(hist_x, axis=0)
        sigma = np.std(hist_x, axis=0)
        sigma = np.where(sigma < 1e-9, 1.0, sigma)

        hist_z = (hist_x - mu) / sigma
        cur_z = (cur_x - mu) / sigma

        dists = np.linalg.norm(hist_z - cur_z, axis=1)
        nearest_idx = np.argsort(dists)[:top_k]
        fwd_rets = usable["future_return"].to_numpy(dtype=float)[nearest_idx]

        up_rate = float(np.mean(fwd_rets > 0.0)) * 100.0
        med_ret = float(np.median(fwd_rets)) * 100.0
        return PatternMatchSummary(
            similar_bars_found=len(nearest_idx),
            historical_up_rate=round(up_rate, 1),
            median_forward_return_pct=round(med_ret, 3),
            note=f"Top-{len(nearest_idx)} nearest historical states (strictly lagged).",
        )

    def evaluate_walk_forward(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Run chronological train/val/test and expanding walk-forward validation."""
        feat_df = build_causal_dataset(
            df, horizon_bars=self.ml_config.horizon_bars, strategy_cfg=self.strategy_config
        )
        supervised = feat_df.dropna(
            subset=FEATURE_COLUMNS + ["future_trend_up", "future_realized_vol"]
        ).reset_index(drop=True)

        if len(supervised) < self.ml_config.min_training_bars:
            return {
                "status": "INSUFFICIENT_DATA",
                "samples": len(supervised),
                "required": self.ml_config.min_training_bars,
                "walk_forward_accuracy": None,
                "volatility_mae_pct": None,
            }

        X = supervised[FEATURE_COLUMNS].to_numpy(dtype=float)
        y_trend = supervised["future_trend_up"].to_numpy(dtype=int)
        y_vol = supervised["future_realized_vol"].to_numpy(dtype=float)

        split = chronological_train_val_test_split(
            len(supervised),
            train_ratio=self.ml_config.train_ratio,
            val_ratio=self.ml_config.val_ratio,
            purge_bars=self.ml_config.purge_bars,
        )
        wf_folds = walk_forward_splits(
            len(supervised),
            n_splits=self.ml_config.walk_forward_splits,
            min_train_size=max(60, len(split.train_idx) // 2),
            purge_bars=self.ml_config.purge_bars,
        )

        if not SKLEARN_AVAILABLE:
            # Pure NumPy baseline fallback
            maj_class = int(np.mean(y_trend[split.train_idx]) >= 0.5)
            test_acc = float(np.mean(y_trend[split.test_idx] == maj_class))
            vol_pred = float(np.mean(y_vol[split.train_idx]))
            vol_mae = float(np.mean(np.abs(y_vol[split.test_idx] - vol_pred))) * 100.0
            return {
                "status": "NUMPY_BASELINE_ONLY",
                "samples": len(supervised),
                "walk_forward_accuracy": round(test_acc * 100.0, 2),
                "chronological_test_accuracy": round(test_acc * 100.0, 2),
                "volatility_mae_pct": round(vol_mae, 4),
                "folds": [],
            }

        fold_accs: List[float] = []
        fold_maes: List[float] = []
        fold_details: List[Dict[str, Any]] = []

        for fold in wf_folds:
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[fold.train_idx])
            X_te = scaler.transform(X[fold.test_idx])

            y_tr = y_trend[fold.train_idx]
            y_te = y_trend[fold.test_idx]
            if len(np.unique(y_tr)) < 2:
                acc = float(np.mean(y_te == y_tr[0]))
            else:
                clf = LogisticRegression(C=0.5, max_iter=500, random_state=42)
                clf.fit(X_tr, y_tr)
                acc = float(np.mean(clf.predict(X_te) == y_te))

            reg = Ridge(alpha=5.0, random_state=42)
            reg.fit(X_tr, y_vol[fold.train_idx])
            vol_hat = np.clip(reg.predict(X_te), 0.0, None)
            mae = float(np.mean(np.abs(y_vol[fold.test_idx] - vol_hat))) * 100.0

            fold_accs.append(acc)
            fold_maes.append(mae)
            fold_details.append(
                {
                    "fold": fold.fold_id,
                    "train_bars": len(fold.train_idx),
                    "test_bars": len(fold.test_idx),
                    "accuracy_pct": round(acc * 100.0, 2),
                    "vol_mae_pct": round(mae, 4),
                }
            )

        # Chronological holdout test accuracy
        scaler_ho = StandardScaler()
        X_tr_ho = scaler_ho.fit_transform(X[split.train_idx])
        X_te_ho = scaler_ho.transform(X[split.test_idx])
        y_tr_ho = y_trend[split.train_idx]
        if len(np.unique(y_tr_ho)) < 2:
            ho_acc = float(np.mean(y_trend[split.test_idx] == y_tr_ho[0]))
        else:
            clf_ho = RandomForestClassifier(
                n_estimators=60, max_depth=4, min_samples_leaf=8, random_state=42
            )
            clf_ho.fit(X_tr_ho, y_tr_ho)
            ho_acc = float(np.mean(clf_ho.predict(X_te_ho) == y_trend[split.test_idx]))

        mean_wf_acc = float(np.mean(fold_accs)) * 100.0 if fold_accs else ho_acc * 100.0
        mean_mae = float(np.mean(fold_maes)) if fold_maes else None
        maj_rate = float(max(np.mean(y_trend[split.test_idx]), 1.0 - np.mean(y_trend[split.test_idx]))) * 100.0

        return {
            "status": "VALIDATED",
            "samples": len(supervised),
            "train_bars": len(split.train_idx),
            "val_bars": len(split.val_idx),
            "test_bars": len(split.test_idx),
            "walk_forward_accuracy": round(mean_wf_acc, 2),
            "chronological_test_accuracy": round(ho_acc * 100.0, 2),
            "baseline_majority_accuracy": round(maj_rate, 2),
            "volatility_mae_pct": round(mean_mae, 4) if mean_mae is not None else None,
            "folds": fold_details,
            "bias_controls": {
                "chronological_split": True,
                "purge_bars": self.ml_config.purge_bars,
                "strictly_causal_features": True,
                "survivorship_bias_note": (
                    "Evaluated on explicitly selected index/commodity/crypto series; "
                    "not generalized across delisted contracts without survivorship adjustment."
                ),
            },
            "evidence_note": (
                "Out-of-sample walk-forward accuracy near baseline confirms markets are noisy; "
                "use ML strictly as secondary context."
            ),
        }

    def assess_current_state(
        self, df: pd.DataFrame, include_walk_forward: bool = False
    ) -> MLAssessment:
        """Compute regime, trend score, vol forecast, signal quality, and similar patterns."""
        feat_df = build_causal_dataset(
            df, horizon_bars=self.ml_config.horizon_bars, strategy_cfg=self.strategy_config
        )
        latest_row = feat_df.iloc[-1]
        regime = self.classify_regime_from_row(latest_row)
        patterns = self.find_historical_patterns(
            feat_df, horizon_bars=self.ml_config.horizon_bars
        )

        supervised = feat_df.dropna(
            subset=FEATURE_COLUMNS + ["future_trend_up", "future_realized_vol", "future_return"]
        ).reset_index(drop=True)

        if (
            not self.ml_config.enabled
            or len(supervised) < self.ml_config.min_training_bars
            or latest_row[FEATURE_COLUMNS].isna().any()
        ):
            return MLAssessment(
                regime_label=regime,
                trend_up_score=patterns.historical_up_rate if patterns else None,
                forecast_volatility_pct=round(float(latest_row.get("realized_vol_10", 0.0)) * 100.0, 4)
                if pd.notna(latest_row.get("realized_vol_10"))
                else None,
                signal_quality_score=patterns.historical_up_rate if patterns else None,
                pattern_summary=patterns,
                walk_forward_accuracy=None,
                volatility_mae_pct=None,
                model_backend="HEURISTIC_FALLBACK",
            )

        wf_stats = self.evaluate_walk_forward(df) if include_walk_forward else {}
        cur_X = latest_row[FEATURE_COLUMNS].to_numpy(dtype=float).reshape(1, -1)

        if not SKLEARN_AVAILABLE:
            return MLAssessment(
                regime_label=regime,
                trend_up_score=patterns.historical_up_rate if patterns else 50.0,
                forecast_volatility_pct=round(float(latest_row["realized_vol_10"]) * 100.0, 4),
                signal_quality_score=patterns.historical_up_rate if patterns else 50.0,
                pattern_summary=patterns,
                walk_forward_accuracy=wf_stats.get("walk_forward_accuracy"),
                volatility_mae_pct=wf_stats.get("volatility_mae_pct"),
                model_backend="NUMPY_FALLBACK",
                diagnostics=wf_stats,
            )

        # Fit strictly on historical completed bars (excluding trailing horizon_bars)
        X_hist = supervised[FEATURE_COLUMNS].to_numpy(dtype=float)
        y_trend = supervised["future_trend_up"].to_numpy(dtype=int)
        y_vol = supervised["future_realized_vol"].to_numpy(dtype=float)
        y_quality = (supervised["future_return"].abs() > 0.0025).astype(int).to_numpy()

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_hist)
        cur_scaled = scaler.transform(cur_X)

        trend_score = 50.0
        if len(np.unique(y_trend)) >= 2:
            trend_clf = LogisticRegression(C=0.5, max_iter=200, random_state=42)
            trend_clf.fit(X_scaled, y_trend)
            trend_score = float(trend_clf.predict_proba(cur_scaled)[0, 1]) * 100.0

        vol_reg = Ridge(alpha=5.0, random_state=42)
        vol_reg.fit(X_scaled, y_vol)
        vol_forecast = max(0.0, float(vol_reg.predict(cur_scaled)[0])) * 100.0

        quality_score = 50.0
        if len(np.unique(y_quality)) >= 2:
            qual_clf = LogisticRegression(C=0.5, max_iter=200, random_state=42)
            qual_clf.fit(X_scaled, y_quality)
            quality_score = float(qual_clf.predict_proba(cur_scaled)[0, 1]) * 100.0

        return MLAssessment(
            regime_label=regime,
            trend_up_score=round(trend_score, 1),
            forecast_volatility_pct=round(vol_forecast, 4),
            signal_quality_score=round(quality_score, 1),
            pattern_summary=patterns,
            walk_forward_accuracy=wf_stats.get("walk_forward_accuracy"),
            volatility_mae_pct=wf_stats.get("volatility_mae_pct"),
            model_backend="SCIKIT_LEARN_WALK_FORWARD",
            diagnostics=wf_stats,
        )
