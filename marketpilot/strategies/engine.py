"""Strategy engine orchestrating market validation, trading hours, ML context, and dedup."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, Optional

from marketpilot.ai_models.regime_ml import MarketMLSuite
from marketpilot.config import AppConfig
from marketpilot.data.base import MarketBundle
from marketpilot.database import DatabaseManager
from marketpilot.models import DataStatus, MarketTrend, TradeSignal
from marketpilot.strategies.scoring import MultiFactorStrategyEngine
from marketpilot.utils.time_utils import ensure_ist, is_market_open, now_ist


class StrategyOrchestrator:
    """Runs strategy analysis per instrument with validation and duplicate-signal checks."""

    def __init__(
        self,
        config: AppConfig,
        db: Optional[DatabaseManager] = None,
        ml_suite: Optional[MarketMLSuite] = None,
    ) -> None:
        self.config = config
        self.db = db
        self.ml_suite = ml_suite
        self.scorer = MultiFactorStrategyEngine(
            config.strategy, min_risk_reward=config.risk.min_risk_reward_ratio
        )

    def generate_signal(
        self,
        bundle: MarketBundle,
        enforce_market_hours: bool = False,
        as_of: Optional[datetime] = None,
        persist_signal: bool = True,
    ) -> TradeSignal:
        spec = self.config.instruments[bundle.instrument]
        ts = ensure_ist(as_of) if as_of else now_ist()

        # 1. Fail-safe on stale, missing, restricted, or unavailable data
        if not bundle.validation.is_valid or bundle.display_status in {
            DataStatus.DATA_UNAVAILABLE,
            DataStatus.ACCESS_RESTRICTED,
        }:
            return self.scorer._no_trade(
                spec=spec,
                ts=ts,
                timeframe=self.config.strategy.primary_timeframe,
                data_source=bundle.data_source,
                data_status=bundle.display_status,
                paper_trading_permitted=False,
                is_simulated=bundle.is_simulated,
                reasons=[
                    f"Actionable signals HALTED ({bundle.display_status.value} / {bundle.validation.status.value}): "
                    + "; ".join(bundle.validation.issues or bundle.warnings or ["Feed invalid."])
                ],
                trend=MarketTrend.UNKNOWN,
            )

        # 2. Optional live trading-hours check (respects NSE/BSE vs MCX vs 24x7 BTC)
        if enforce_market_hours:
            is_open, hours_msg = is_market_open(spec, ts)
            if not is_open:
                return self.scorer._no_trade(
                    spec=spec,
                    ts=ts,
                    timeframe=self.config.strategy.primary_timeframe,
                    data_source=bundle.data_source,
                    data_status=bundle.display_status,
                    paper_trading_permitted=bundle.paper_trading_permitted,
                    is_simulated=bundle.is_simulated,
                    reasons=[f"Market closed: {hours_msg}"],
                    trend=MarketTrend.UNKNOWN,
                )

        # 3. Optional non-blocking ML context (kept strictly separate from verified indicator readings)
        ml_regime: Optional[str] = None
        ml_quality: Optional[float] = None
        primary_df = bundle.frames.get(self.config.strategy.primary_timeframe)
        if self.ml_suite is not None and primary_df is not None and self.config.ml.enabled:
            try:
                ml_out = self.ml_suite.assess_current_state(primary_df)
                ml_regime = ml_out.regime_label
                ml_quality = ml_out.signal_quality_score
            except Exception:
                ml_regime = "UNAVAILABLE"
                ml_quality = None

        signal = self.scorer.evaluate(
            instrument_spec=spec,
            frames=bundle.frames,
            option_chain=bundle.option_chain,
            data_source=bundle.data_source,
            data_status=bundle.display_status,
            paper_trading_permitted=bundle.paper_trading_permitted,
            is_simulated=bundle.is_simulated,
            ml_regime=ml_regime,
            ml_quality_score=ml_quality,
            as_of=ts,
        )

        # 4. Duplicate-signal prevention within cooldown window
        if signal.is_actionable and self.db is not None:
            last_sig = self.db.get_last_actionable_signal(
                signal.instrument, signal.direction.value
            )
            if last_sig:
                last_ts = ensure_ist(datetime.fromisoformat(last_sig["signal_timestamp"]))
                age_min = (ensure_ist(signal.signal_timestamp) - last_ts).total_seconds() / 60.0
                if 0.0 <= age_min < self.config.strategy.duplicate_signal_cooldown_minutes:
                    signal = self.scorer._no_trade(
                        spec=spec,
                        ts=signal.signal_timestamp,
                        timeframe=signal.timeframe,
                        data_source=signal.data_source,
                        data_status=signal.data_status,
                        paper_trading_permitted=signal.paper_trading_permitted,
                        is_simulated=signal.is_simulated,
                        reasons=[
                            f"Duplicate {signal.direction.value} signal suppressed within "
                            f"{self.config.strategy.duplicate_signal_cooldown_minutes}m cooldown "
                            f"(last signal {age_min:.1f}m ago)."
                        ],
                        trend=signal.market_trend,
                        confidence=signal.confidence_score,
                        ml_regime=ml_regime,
                        ml_quality_score=ml_quality,
                        indicator_readings=signal.indicator_readings,
                        sub_scores=signal.sub_strategy_scores,
                    )

        if persist_signal and self.db is not None:
            self.db.save_signal(signal)

        return signal

    def scan_all(
        self,
        bundles: Dict[str, MarketBundle],
        enforce_market_hours: bool = False,
        persist_signals: bool = True,
    ) -> Dict[str, TradeSignal]:
        return {
            inst: self.generate_signal(
                bundle,
                enforce_market_hours=enforce_market_hours,
                persist_signal=persist_signals,
            )
            for inst, bundle in bundles.items()
        }
