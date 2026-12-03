"""Tests for RiskManager, SQLite PaperTradingEngine, and DisabledLiveExecutionAdapter."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from marketpilot.config import load_config
from marketpilot.database import DatabaseManager
from marketpilot.execution.disabled_live import (
    DisabledLiveExecutionAdapter,
    LiveTradingDisabledError,
)
from marketpilot.models import Direction, MarketTrend, TradeSignal
from marketpilot.paper_trading.engine import PaperTradingEngine
from marketpilot.risk.manager import RiskManager
from marketpilot.utils.time_utils import IST


def _make_btc_signal(
    entry: float = 8_000_000.0,
    sl: float = 7_920_000.0,
    t1: float = 8_160_000.0,
    t2: float = 8_240_000.0,
    direction: Direction = Direction.LONG,
    ts: datetime | None = None,
) -> TradeSignal:
    t = ts or datetime(2026, 12, 2, 12, 0, tzinfo=IST)
    return TradeSignal(
        signal_id=f"SIG-TEST-{uuid.uuid4().hex[:6]}",
        instrument="BTCINR",
        direction=direction,
        entry_low=entry * 0.999,
        entry_high=entry * 1.001,
        entry_price=entry,
        stop_loss=sl,
        target_1=t1,
        target_2=t2,
        risk_reward_ratio=round(abs(t1 - entry) / abs(entry - sl), 2),
        confidence_score=76.0,
        strategy_name="MTF_CONFLUENCE_V1",
        strategy_reasons=["Test confluence"],
        market_trend=MarketTrend.BULLISH,
        signal_timestamp=t,
        invalidation_conditions=["Close below SL"],
    )


def test_disabled_live_execution_fails_safely():
    guard = DisabledLiveExecutionAdapter()
    assert guard.is_live_enabled() is False
    with pytest.raises(LiveTradingDisabledError, match="PAPER TRADING MODE"):
        guard.place_order(symbol="NIFTY", qty=65)


def test_risk_manager_position_sizing_and_lot_rejection():
    cfg = load_config()
    rm = RiskManager(cfg.risk)

    # BTCINR fractional sizing passes within ₹125 risk budget (0.5% of ₹25,000)
    btc_sig = _make_btc_signal()
    res_btc = rm.evaluate_trade(
        signal=btc_sig,
        spec=cfg.instruments["BTCINR"],
        account_equity_inr=25000.0,
        available_cash_inr=25000.0,
        open_positions=[],
        recent_trades=[],
        daily_realized_pnl_inr=0.0,
    )
    assert res_btc.approved is True
    assert res_btc.recommended_qty > 0
    assert res_btc.risk_amount_inr <= 125.0

    # Oversized fixed-lot instrument (NIFTY 65 qty with ₹30 option SL -> ₹1,950 > ₹125) is rejected
    nifty_sig = TradeSignal(
        signal_id="SIG-NIFTY-1",
        instrument="NIFTY50",
        direction=Direction.CALL,
        entry_low=24490,
        entry_high=24510,
        entry_price=24500,
        stop_loss=24450,
        target_1=24600,
        target_2=24650,
        risk_reward_ratio=2.0,
        confidence_score=75.0,
        strategy_name="MTF_CONFLUENCE_V1",
        strategy_reasons=["Test"],
        market_trend=MarketTrend.BULLISH,
        signal_timestamp=datetime(2026, 12, 2, 12, 0, tzinfo=IST),
        invalidation_conditions=["SL hit"],
    )
    res_nifty = rm.evaluate_trade(
        signal=nifty_sig,
        spec=cfg.instruments["NIFTY50"],
        account_equity_inr=25000.0,
        available_cash_inr=25000.0,
        open_positions=[],
        recent_trades=[],
        daily_realized_pnl_inr=0.0,
    )
    assert res_nifty.approved is False
    assert "exceeds per-trade risk budget" in res_nifty.reasons[0]


def test_risk_manager_enforces_rr_sl_and_anti_tilt_rules():
    cfg = load_config()
    rm = RiskManager(cfg.risk)

    # R:R below 1:2 rejected
    bad_rr = _make_btc_signal(entry=8_000_000, sl=7_900_000, t1=8_100_000, t2=8_150_000)
    res_rr = rm.evaluate_trade(
        bad_rr, cfg.instruments["BTCINR"], 25000.0, 25000.0, [], [], 0.0
    )
    assert not res_rr.approved
    assert "Risk-to-reward" in res_rr.reasons[0]

    # Missing/invalid stop loss rejected
    bad_sl = _make_btc_signal(entry=8_000_000, sl=0.0, t1=8_200_000, t2=8_300_000)
    res_sl = rm.evaluate_trade(
        bad_sl, cfg.instruments["BTCINR"], 25000.0, 25000.0, [], [], 0.0
    )
    assert not res_sl.approved


def test_paper_trading_lifecycle_sqlite_and_kill_switches(tmp_path: Path):
    cfg = load_config()
    db = DatabaseManager(tmp_path / "paper.db", initial_capital_inr=25000.0)
    engine = PaperTradingEngine(cfg, db)
    now = datetime(2026, 12, 2, 11, 0, tzinfo=IST)

    sig = _make_btc_signal(ts=now)
    pos, rr = engine.submit_signal(sig, as_of=now)
    assert rr.approved and pos is not None
    p_open = db.get_portfolio_state()
    assert p_open["open_positions_count"] == 1
    assert abs(p_open["equity_inr"] - (25000.0 - pos.entry_cost_inr)) < 0.05

    # Averaging down blocked for same instrument
    sig2 = _make_btc_signal(ts=now + timedelta(minutes=5))
    pos2, rr2 = engine.submit_signal(sig2, as_of=now + timedelta(minutes=5))
    assert pos2 is None and not rr2.approved
    assert "Averaging down" in rr2.reasons[0]

    # Mark-to-market Target 1 hit trails SL to breakeven
    closed_t1 = engine.mark_to_market(
        {"BTCINR": 8_165_000.0},
        bar_ohlc_map={"BTCINR": (8_010_000.0, 8_170_000.0)},
        at_time=now + timedelta(minutes=15),
    )
    assert closed_t1 == []
    updated_pos = db.get_open_positions("BTCINR")[0]
    assert updated_pos.target_1_hit is True
    assert updated_pos.stop_loss == updated_pos.entry_price

    # Target 2 hit closes position and persists net P&L cleanly
    closed_t2 = engine.mark_to_market(
        {"BTCINR": 8_250_000.0},
        bar_ohlc_map={"BTCINR": (8_150_000.0, 8_260_000.0)},
        at_time=now + timedelta(minutes=30),
    )
    assert len(closed_t2) == 1
    trade = closed_t2[0]
    assert trade.exit_reason == "TARGET_2_HIT"
    assert trade.net_pnl_inr > 0
    p_state = db.get_portfolio_state()
    assert p_state["open_positions_count"] == 0
    assert abs(p_state["equity_inr"] - (25000.0 + trade.net_pnl_inr)) < 0.05

    # Emergency stop blocks all trades
    engine.activate_emergency_stop("Unit test halt")
    sig3 = _make_btc_signal(ts=now + timedelta(minutes=45))
    pos3, rr3 = engine.submit_signal(sig3, as_of=now + timedelta(minutes=45))
    assert pos3 is None and not rr3.approved
    assert "EMERGENCY STOP" in rr3.reasons[0]

    # Saving NO_TRADE signal with None price levels persists cleanly in SQLite
    no_trade_sig = TradeSignal(
        signal_id="SIG-NT-1",
        instrument="NIFTY50",
        direction=Direction.NO_TRADE,
        entry_low=None,
        entry_high=None,
        entry_price=None,
        stop_loss=None,
        target_1=None,
        target_2=None,
        risk_reward_ratio=0.0,
        confidence_score=0.0,
        strategy_name="MTF_CONFLUENCE_V2",
        strategy_reasons=["No setup"],
        market_trend=MarketTrend.SIDEWAYS,
        signal_timestamp=now,
        invalidation_conditions=["None"],
    )
    db.save_signal(no_trade_sig)
    assert any(s["signal_id"] == "SIG-NT-1" for s in db.get_recent_signals(10))
