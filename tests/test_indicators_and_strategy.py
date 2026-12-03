"""Tests for technical indicators, multi-timeframe context, and strategy scoring."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from marketpilot.config import load_config
from marketpilot.data.demo_data import DemoMarketDataAdapter
from marketpilot.data.market_service import MarketDataService
from marketpilot.indicators.technical import (
    compute_indicators,
    compute_multi_timeframe_context,
    detect_breakout_breakdown,
    detect_support_resistance,
)
from marketpilot.models import Direction, FeedStatus
from marketpilot.strategies.engine import StrategyOrchestrator
from marketpilot.utils.time_utils import IST


def test_all_indicators_computed_cleanly():
    adapter = DemoMarketDataAdapter(seed=42, reference_time=datetime(2026, 12, 2, 14, 30, tzinfo=IST))
    df = adapter.fetch_ohlcv("BTCINR", "15m", limit=180)
    ind = compute_indicators(df)

    expected_cols = {
        "ema_9",
        "ema_21",
        "ema_50",
        "rsi",
        "macd",
        "macd_signal",
        "macd_hist",
        "vwap",
        "atr",
        "bb_upper",
        "bb_mid",
        "bb_lower",
        "adx",
        "plus_di",
        "minus_di",
        "volume_sma",
        "volume_ratio",
        "obv",
    }
    assert expected_cols.issubset(set(ind.columns))
    assert not ind[["ema_9", "ema_21", "ema_50", "rsi", "macd", "vwap", "adx"]].iloc[-1].isna().any()
    assert 0.0 <= float(ind["rsi"].iloc[-1]) <= 100.0

    sr = detect_support_resistance(ind)
    assert sr.nearest_support is not None
    assert sr.nearest_resistance is not None
    bo = detect_breakout_breakdown(ind, sr)
    assert isinstance(bo.description, str)


def test_multi_timeframe_and_instrument_specific_directions():
    cfg = load_config()
    ref = datetime(2026, 12, 2, 14, 30, tzinfo=IST)
    demo = DemoMarketDataAdapter(seed=42, reference_time=ref)
    service = MarketDataService(cfg, demo_adapter=demo)
    orch = StrategyOrchestrator(cfg)

    for inst in ["NIFTY50", "SENSEX", "CRUDEOIL", "BTCINR"]:
        bundle = service.fetch_market_bundle(inst, data_mode="DEMO", limit=200, reference_time=ref)
        assert bundle.validation.is_valid
        assert bundle.validation.status == FeedStatus.DEMO
        mtf = compute_multi_timeframe_context(bundle.frames, cfg.strategy)
        assert set(mtf.keys()) == {"5m", "15m", "1h"}

        sig = orch.generate_signal(bundle, as_of=ref, persist_signal=False)
        assert sig.is_simulated is True
        assert sig.mode_label == "PAPER / SIMULATED"
        assert sig.signal_timestamp.tzinfo is not None
        assert len(sig.strategy_reasons) >= 1
        assert len(sig.invalidation_conditions) >= 1

        if inst in {"NIFTY50", "SENSEX"}:
            assert sig.direction in {Direction.CALL, Direction.PUT, Direction.NO_TRADE}
        else:
            assert sig.direction in {Direction.LONG, Direction.SHORT, Direction.NO_TRADE}


def test_single_indicator_alone_cannot_trigger_trade():
    cfg = load_config()
    cfg.strategy.min_confirming_factors = 3
    # Build flat/choppy series where only 1 small uptick occurs on last bar
    base_ts = datetime(2026, 12, 1, 9, 15, tzinfo=IST)
    rows = []
    for i in range(90):
        px = 1000.0 + (0.5 if i % 2 == 0 else -0.5)
        rows.append(
            {
                "timestamp": base_ts + timedelta(minutes=15 * i),
                "open": px,
                "high": px + 1.0,
                "low": px - 1.0,
                "close": px + (0.4 if i == 89 else 0.0),
                "volume": 100.0,
            }
        )
    df = pd.DataFrame(rows)
    orch = StrategyOrchestrator(cfg)
    from marketpilot.data.base import MarketBundle
    from marketpilot.models import AdapterDeclaration, DataStatus, DataValidationReport

    bundle = MarketBundle(
        instrument="BTCINR",
        data_source="DemoMarketData",
        is_simulated=True,
        frames={"15m": df},
        validation=DataValidationReport(is_valid=True, status=FeedStatus.DEMO),
        declaration=AdapterDeclaration(
            data_source="DemoMarketData",
            instrument="BTCINR",
            data_type="SYNTHETIC_DEMO_OHLCV",
            timestamp=None,
            timezone="Asia/Kolkata",
            historical_or_live="DEMO",
            permissions_or_restrictions="TEST",
            update_frequency="15m",
            freshness="DEMO",
            error_status=None,
            display_status=DataStatus.DEMO_DATA,
            paper_trading_permitted=True,
        ),
    )
    sig = orch.generate_signal(bundle, persist_signal=False)
    assert sig.direction == Direction.NO_TRADE


def test_stale_data_blocks_actionable_signals():
    cfg = load_config()
    demo = DemoMarketDataAdapter(seed=42, reference_time=datetime(2026, 12, 2, 10, 0, tzinfo=IST))
    df = demo.fetch_ohlcv("BTCINR", "15m", limit=150)

    from marketpilot.utils.validation import validate_ohlcv

    # Reference time is 2 hours after last candle -> stale (> 180s)
    rep = validate_ohlcv(
        df,
        timeframe="15m",
        max_age_seconds=180,
        reference_time=datetime(2026, 12, 2, 12, 0, tzinfo=IST),
        is_demo=False,
    )
    assert not rep.is_valid
    assert rep.status == FeedStatus.STALE

    from marketpilot.data.base import MarketBundle
    from marketpilot.models import AdapterDeclaration, DataStatus

    orch = StrategyOrchestrator(cfg)
    bundle = MarketBundle(
        instrument="BTCINR",
        data_source="CoinDCXMarketData",
        is_simulated=False,
        frames={"15m": df},
        validation=rep,
        declaration=AdapterDeclaration(
            data_source="CoinDCXMarketData",
            instrument="BTCINR",
            data_type="LIVE_CRYPTO_SPOT",
            timestamp=rep.latest_timestamp,
            timezone="Asia/Kolkata",
            historical_or_live="LIVE",
            permissions_or_restrictions="ANALYSIS_ONLY",
            update_frequency="15m",
            freshness="STALE",
            error_status="STALE",
            display_status=DataStatus.DATA_UNAVAILABLE,
            paper_trading_permitted=False,
        ),
    )
    sig = orch.generate_signal(bundle, persist_signal=False)
    assert sig.direction == Direction.NO_TRADE
    assert "HALTED" in sig.strategy_reasons[0]
