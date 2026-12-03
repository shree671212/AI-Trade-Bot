"""SQLite-persisted PaperBroker (strictly SIMULATED orders on authorized datasets only)."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from marketpilot.config import AppConfig
from marketpilot.data.adapters import validate_paper_source_for_signal
from marketpilot.database import DatabaseManager
from marketpilot.models import (
    PaperPosition,
    PaperTrade,
    PositionStatus,
    RiskCheckResult,
    TradeSignal,
)
from marketpilot.risk.costs import estimate_side_cost
from marketpilot.risk.manager import RiskManager
from marketpilot.utils.time_utils import ensure_ist, now_ist

logger = logging.getLogger("marketpilot.paper_trading")


class SourceRestrictionError(PermissionError):
    """Raised when a restricted live/Zerodha source attempts to enter PaperBroker."""


class PaperBroker:
    """Executes simulated entries/exits strictly on authorized DEMO / HISTORICAL datasets."""

    def __init__(
        self,
        config: AppConfig,
        db: DatabaseManager,
        risk_manager: Optional[RiskManager] = None,
    ) -> None:
        self.config = config
        self.db = db
        self.risk_manager = risk_manager or RiskManager(config.risk)

    def _roll_daily_kill_switch_if_new_day(self, at_time: datetime) -> None:
        today_str = ensure_ist(at_time).strftime("%Y-%m-%d")
        saved_date = self.db.get_state_value("daily_kill_switch_date", today_str)
        if saved_date != today_str:
            self.db.set_state_value("daily_kill_switch", "false")
            self.db.set_state_value("daily_kill_switch_date", today_str)

    def is_emergency_stop_active(self) -> bool:
        return self.db.get_state_value("emergency_stop", "false").lower() == "true"

    def is_daily_kill_switch_active(self, at_time: Optional[datetime] = None) -> bool:
        ts = ensure_ist(at_time) if at_time else now_ist()
        self._roll_daily_kill_switch_if_new_day(ts)
        return self.db.get_state_value("daily_kill_switch", "false").lower() == "true"

    def activate_emergency_stop(self, reason: str = "Manual emergency stop triggered") -> None:
        self.db.set_state_value("emergency_stop", "true")
        self.db.log_risk_event("EMERGENCY_STOP", reason)
        logger.warning("EMERGENCY STOP ACTIVATED: %s", reason)

    def clear_emergency_stop(self) -> None:
        self.db.set_state_value("emergency_stop", "false")
        self.db.log_risk_event("EMERGENCY_STOP_CLEARED", "Global emergency stop cleared by user.")

    def activate_daily_kill_switch(self, reason: str) -> None:
        self.db.set_state_value("daily_kill_switch", "true")
        self.db.set_state_value("daily_kill_switch_date", now_ist().strftime("%Y-%m-%d"))
        self.db.log_risk_event("DAILY_KILL_SWITCH", reason)
        logger.warning("DAILY KILL SWITCH ACTIVATED: %s", reason)

    def open(
        self,
        signal: TradeSignal,
        as_of: Optional[datetime] = None,
        raise_on_restricted: bool = False,
    ) -> Tuple[Optional[PaperPosition], RiskCheckResult]:
        """Validate source permissions & RiskManager, then open a simulated position."""
        # MANDATORY SOURCE RESTRICTION GATE (blocks Zerodha live & restricted feeds)
        source_ok, source_reason = validate_paper_source_for_signal(signal)
        if not source_ok:
            self.db.log_risk_event(
                "SOURCE_RESTRICTED_REJECTED",
                source_reason,
                instrument=signal.instrument,
                details={
                    "signal_id": signal.signal_id,
                    "data_source": signal.data_source,
                    "data_status": signal.data_status.value,
                    "paper_trading_permitted": signal.paper_trading_permitted,
                },
            )
            logger.warning("PaperBroker blocked trade: %s", source_reason)
            if raise_on_restricted:
                raise SourceRestrictionError(source_reason)
            return None, RiskCheckResult(approved=False, reasons=[source_reason])

        ts = ensure_ist(as_of) if as_of else ensure_ist(signal.signal_timestamp)
        self._roll_daily_kill_switch_if_new_day(ts)

        spec = self.config.instruments[signal.instrument]
        portfolio = self.db.get_portfolio_state()
        open_positions = self.db.get_open_positions()
        recent_trades = self.db.get_trades(limit=50)
        daily_realized = self.db.get_daily_realized_pnl(ts.strftime("%Y-%m-%d"))
        starting_day_equity = max(
            float(portfolio["initial_capital_inr"]),
            float(portfolio["equity_inr"]) - daily_realized,
        )

        deployed_notional = sum(p.entry_price * p.quantity for p in open_positions)
        available_cash = max(0.0, float(portfolio["cash_balance_inr"]) - deployed_notional)

        risk_res = self.risk_manager.evaluate_trade(
            signal=signal,
            spec=spec,
            account_equity_inr=float(portfolio["equity_inr"]),
            available_cash_inr=available_cash,
            open_positions=open_positions,
            recent_trades=recent_trades,
            daily_realized_pnl_inr=daily_realized,
            starting_day_equity_inr=starting_day_equity,
            emergency_stop=self.is_emergency_stop_active(),
            daily_kill_switch=self.is_daily_kill_switch_active(ts),
            current_time=ts,
        )

        if not risk_res.approved:
            self.db.log_risk_event(
                "TRADE_REJECTED",
                "; ".join(risk_res.reasons),
                instrument=signal.instrument,
                details={"signal_id": signal.signal_id, "direction": signal.direction.value},
            )
            return None, risk_res

        trade_symbol, entry_price, sl, t1, t2 = self.risk_manager.resolve_execution_levels(signal)
        qty = risk_res.recommended_qty
        side = "SELL" if signal.direction.value == "SHORT" else "BUY"
        entry_cost = estimate_side_cost(spec, entry_price, qty, side).total_cost

        pos = PaperPosition(
            position_id=f"POS-{signal.instrument}-{uuid.uuid4().hex[:8].upper()}",
            signal_id=signal.signal_id,
            instrument=signal.instrument,
            trade_symbol=trade_symbol,
            direction=signal.direction.value,
            strategy_name=signal.strategy_name,
            quantity=qty,
            entry_price=entry_price,
            stop_loss=sl,
            target_1=t1,
            target_2=t2,
            entry_timestamp=ts,
            entry_cost_inr=round(entry_cost, 2),
            risk_amount_inr=risk_res.risk_amount_inr,
            status=PositionStatus.OPEN,
            current_price=entry_price,
            unrealized_pnl_inr=0.0,
            target_1_hit=False,
            is_simulated=True,
            data_source=f"{signal.data_source} ({signal.data_status.value})",
            notes="PAPER / SIMULATED",
        )

        self.db.update_portfolio_cash_and_pnl(
            cash_delta=-round(entry_cost, 2),
            realized_pnl_delta=0.0,
            cost_delta=round(entry_cost, 2),
        )
        self.db.save_position(pos)
        logger.info(
            "Opened SIMULATED paper position %s [%s]: %s %s qty=%s @ %.2f (SL=%.2f, T1=%.2f)",
            pos.position_id,
            pos.data_source,
            pos.direction,
            pos.trade_symbol,
            pos.quantity,
            pos.entry_price,
            pos.stop_loss,
            pos.target_1,
        )
        return pos, risk_res

    def submit_signal(
        self,
        signal: TradeSignal,
        as_of: Optional[datetime] = None,
    ) -> Tuple[Optional[PaperPosition], RiskCheckResult]:
        """Alias for PaperBroker.open()."""
        return self.open(signal, as_of=as_of)

    def close(
        self,
        position: PaperPosition,
        exit_price: float,
        exit_reason: str,
        exit_time: Optional[datetime] = None,
    ) -> PaperTrade:
        """Close an open simulated position, calculate net P&L, and record in SQLite."""
        ts = ensure_ist(exit_time) if exit_time else now_ist()
        spec = self.config.instruments[position.instrument]
        is_short = position.direction == "SHORT"
        exit_side = "BUY" if is_short else "SELL"
        exit_cost = estimate_side_cost(spec, exit_price, position.quantity, exit_side).total_cost

        if is_short:
            gross_pnl = (position.entry_price - exit_price) * position.quantity
        else:
            gross_pnl = (exit_price - position.entry_price) * position.quantity

        total_costs = round(position.entry_cost_inr + exit_cost, 2)
        net_pnl = round(gross_pnl - total_costs, 2)
        r_mult = round(net_pnl / max(1e-6, position.risk_amount_inr), 2)

        position.status = PositionStatus.CLOSED
        position.current_price = exit_price
        position.unrealized_pnl_inr = 0.0
        self.db.save_position(position)

        self.db.update_portfolio_cash_and_pnl(
            cash_delta=round(gross_pnl - exit_cost, 2),
            realized_pnl_delta=net_pnl,
            cost_delta=round(exit_cost, 2),
        )

        trade = PaperTrade(
            trade_id=f"TRD-{position.instrument}-{uuid.uuid4().hex[:8].upper()}",
            position_id=position.position_id,
            signal_id=position.signal_id,
            instrument=position.instrument,
            trade_symbol=position.trade_symbol,
            direction=position.direction,
            strategy_name=position.strategy_name,
            quantity=position.quantity,
            entry_price=position.entry_price,
            exit_price=round(exit_price, 2),
            stop_loss=position.stop_loss,
            target_1=position.target_1,
            target_2=position.target_2,
            entry_timestamp=position.entry_timestamp,
            exit_timestamp=ts,
            exit_reason=exit_reason,
            gross_pnl_inr=round(gross_pnl, 2),
            total_costs_inr=total_costs,
            net_pnl_inr=net_pnl,
            risk_amount_inr=position.risk_amount_inr,
            r_multiple=r_mult,
            is_simulated=True,
            data_source=position.data_source,
        )
        self.db.save_trade(trade)
        logger.info(
            "Closed SIMULATED trade %s (%s): Net P&L ₹%.2f (%s)",
            trade.trade_id,
            trade.trade_symbol,
            trade.net_pnl_inr,
            trade.exit_reason,
        )
        return trade

    def close_position(
        self,
        position: PaperPosition,
        exit_price: float,
        exit_reason: str,
        exit_time: Optional[datetime] = None,
    ) -> PaperTrade:
        """Backward-compatible alias for PaperBroker.close()."""
        return self.close(position, exit_price, exit_reason, exit_time=exit_time)

    def mark_to_market(
        self,
        price_map: Dict[str, float],
        bar_ohlc_map: Optional[Dict[str, Tuple[float, float]]] = None,
        at_time: Optional[datetime] = None,
    ) -> List[PaperTrade]:
        """Update unrealized P&L and trigger conservative SL / Target exits."""
        ts = ensure_ist(at_time) if at_time else now_ist()
        open_positions = self.db.get_open_positions()
        closed_trades: List[PaperTrade] = []

        for pos in open_positions:
            price = price_map.get(pos.trade_symbol) or price_map.get(pos.instrument)
            if price is None or price <= 0:
                continue

            bar_low, bar_high = (price, price)
            if bar_ohlc_map and (pos.trade_symbol in bar_ohlc_map or pos.instrument in bar_ohlc_map):
                bar_low, bar_high = bar_ohlc_map.get(
                    pos.trade_symbol, bar_ohlc_map.get(pos.instrument, (price, price))
                )

            is_short = pos.direction == "SHORT"
            if is_short:
                if bar_high >= pos.stop_loss:
                    closed_trades.append(self.close(pos, pos.stop_loss, "SL_HIT", ts))
                    continue
                if bar_low <= pos.target_2:
                    closed_trades.append(self.close(pos, pos.target_2, "TARGET_2_HIT", ts))
                    continue
                if not pos.target_1_hit and bar_low <= pos.target_1:
                    pos.target_1_hit = True
                    pos.stop_loss = pos.entry_price
                unrealized = (pos.entry_price - price) * pos.quantity
            else:
                if bar_low <= pos.stop_loss:
                    closed_trades.append(self.close(pos, pos.stop_loss, "SL_HIT", ts))
                    continue
                if bar_high >= pos.target_2:
                    closed_trades.append(self.close(pos, pos.target_2, "TARGET_2_HIT", ts))
                    continue
                if not pos.target_1_hit and bar_high >= pos.target_1:
                    pos.target_1_hit = True
                    pos.stop_loss = pos.entry_price
                unrealized = (price - pos.entry_price) * pos.quantity

            pos.current_price = round(price, 2)
            pos.unrealized_pnl_inr = round(unrealized, 2)
            self.db.save_position(pos)

        portfolio = self.db.get_portfolio_state()
        daily_realized = self.db.get_daily_realized_pnl(ts.strftime("%Y-%m-%d"))
        start_day_eq = max(
            float(portfolio["initial_capital_inr"]),
            float(portfolio["equity_inr"]) - daily_realized,
        )
        triggered, reason = self.risk_manager.check_daily_kill_switch(
            start_day_eq, daily_realized, float(portfolio["unrealized_pnl_inr"])
        )
        if triggered and not self.is_daily_kill_switch_active(ts):
            self.activate_daily_kill_switch(reason)

        return closed_trades


# Backward-compatible alias
PaperTradingEngine = PaperBroker
