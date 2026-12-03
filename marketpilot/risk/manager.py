"""Risk management engine enforcing strict capital protection & sizing rules."""

from __future__ import annotations

import math
from datetime import datetime
from typing import List, Optional, Tuple

from marketpilot.config import RiskConfig
from marketpilot.models import (
    Direction,
    InstrumentSpec,
    PaperPosition,
    PaperTrade,
    RiskCheckResult,
    TradeSignal,
)
from marketpilot.risk.costs import estimate_round_trip_cost
from marketpilot.utils.time_utils import ensure_ist, now_ist


class RiskManager:
    """Enforces mandatory risk controls, position sizing, kill switches, and anti-tilt guards."""

    def __init__(self, config: RiskConfig) -> None:
        self.config = config

    @staticmethod
    def resolve_execution_levels(signal: TradeSignal) -> Tuple[str, float, float, float, float]:
        """Resolve execution trade_symbol, entry, SL, target_1, target_2 (option premium if option idea)."""
        if signal.option_idea is not None and signal.option_idea.contract.ltp is not None:
            c = signal.option_idea.contract
            return (
                c.tradingsymbol,
                float(c.ltp),
                float(signal.option_idea.stop_loss_premium),
                float(signal.option_idea.target_1_premium),
                float(signal.option_idea.target_2_premium),
            )
        return (
            signal.instrument,
            float(signal.entry_price or 0.0),
            float(signal.stop_loss or 0.0),
            float(signal.target_1 or 0.0),
            float(signal.target_2 or 0.0),
        )

    def check_daily_kill_switch(
        self,
        starting_day_equity_inr: float,
        daily_realized_pnl_inr: float,
        total_unrealized_pnl_inr: float,
    ) -> Tuple[bool, str]:
        """Return (triggered, reason) if daily loss reaches or exceeds daily_max_loss_pct."""
        max_loss_inr = starting_day_equity_inr * self.config.daily_max_loss_pct
        combined_daily_pnl = daily_realized_pnl_inr + total_unrealized_pnl_inr
        if combined_daily_pnl <= -abs(max_loss_inr):
            return True, (
                f"Daily loss limit reached: combined daily P&L ₹{combined_daily_pnl:,.2f} "
                f"<= -₹{max_loss_inr:,.2f} ({self.config.daily_max_loss_pct * 100:.2f}% limit)."
            )
        return False, ""

    def evaluate_trade(
        self,
        signal: TradeSignal,
        spec: InstrumentSpec,
        account_equity_inr: float,
        available_cash_inr: float,
        open_positions: List[PaperPosition],
        recent_trades: List[PaperTrade],
        daily_realized_pnl_inr: float,
        starting_day_equity_inr: Optional[float] = None,
        emergency_stop: bool = False,
        daily_kill_switch: bool = False,
        current_time: Optional[datetime] = None,
    ) -> RiskCheckResult:
        """Validate signal against all risk rules and compute exact position sizing."""
        reasons: List[str] = []
        now = ensure_ist(current_time) if current_time else now_ist()

        if emergency_stop:
            return RiskCheckResult(False, ["Global EMERGENCY STOP is active; all trading halted."])
        if daily_kill_switch:
            return RiskCheckResult(False, ["Daily KILL SWITCH is active for today; no new trades allowed."])
        if not signal.is_actionable or signal.direction == Direction.NO_TRADE:
            return RiskCheckResult(False, ["Signal direction is NO TRADE."])
        if account_equity_inr <= 0:
            return RiskCheckResult(False, ["Account equity must be positive."])

        # Daily loss check
        start_eq = starting_day_equity_inr if starting_day_equity_inr else account_equity_inr
        total_unrealized = sum(p.unrealized_pnl_inr for p in open_positions)
        kill_triggered, kill_reason = self.check_daily_kill_switch(
            start_eq, daily_realized_pnl_inr, total_unrealized
        )
        if kill_triggered:
            return RiskCheckResult(False, [kill_reason])

        # Max open positions check
        if len(open_positions) >= self.config.max_open_positions:
            return RiskCheckResult(
                False,
                [
                    f"Max open positions reached ({len(open_positions)}/{self.config.max_open_positions})."
                ],
            )

        # No averaging down / duplicate instrument exposure
        same_inst_positions = [p for p in open_positions if p.instrument == signal.instrument]
        if same_inst_positions and not self.config.allow_averaging_down:
            return RiskCheckResult(
                False,
                [
                    f"Averaging down / pyramiding blocked: open position already exists for {signal.instrument}."
                ],
            )

        # No revenge trading after recent SL loss or consecutive losses
        if self.config.revenge_cooldown_minutes > 0 and recent_trades:
            inst_trades = [t for t in recent_trades if t.instrument == signal.instrument]
            if inst_trades:
                last_t = max(inst_trades, key=lambda t: t.exit_timestamp)
                mins_since = (now - ensure_ist(last_t.exit_timestamp)).total_seconds() / 60.0
                if (
                    0.0 <= mins_since < self.config.revenge_cooldown_minutes
                    and last_t.net_pnl_inr < 0
                    and "SL" in last_t.exit_reason.upper()
                ):
                    return RiskCheckResult(
                        False,
                        [
                            f"Revenge-trade cooldown active for {signal.instrument}: "
                            f"SL hit {mins_since:.1f}m ago (cooldown {self.config.revenge_cooldown_minutes}m)."
                        ],
                    )

            # Global consecutive losses cooldown
            sorted_recent = sorted(recent_trades, key=lambda t: t.exit_timestamp, reverse=True)
            consec_losses = 0
            for tr in sorted_recent:
                if tr.net_pnl_inr < 0:
                    consec_losses += 1
                else:
                    break
            if consec_losses >= self.config.consecutive_loss_cooldown_threshold:
                last_global = sorted_recent[0]
                mins_since_g = (now - ensure_ist(last_global.exit_timestamp)).total_seconds() / 60.0
                if 0.0 <= mins_since_g < self.config.revenge_cooldown_minutes:
                    return RiskCheckResult(
                        False,
                        [
                            f"Anti-tilt cooldown active after {consec_losses} consecutive losses "
                            f"({mins_since_g:.1f}m / {self.config.revenge_cooldown_minutes}m)."
                        ],
                    )

        trade_symbol, entry_price, sl_val, target_1, _ = self.resolve_execution_levels(signal)
        stop_loss = sl_val

        # Mandatory stop-loss & valid side validation
        if entry_price <= 0 or target_1 <= 0:
            return RiskCheckResult(False, ["Missing valid entry price or target_1 on signal."])
        if self.config.require_stop_loss and stop_loss <= 0:
            return RiskCheckResult(False, ["Stop loss is mandatory and must be > 0."])

        is_short_dir = signal.direction == Direction.SHORT
        if is_short_dir:
            if stop_loss <= entry_price:
                return RiskCheckResult(
                    False, [f"Invalid SHORT stop loss ({stop_loss}) <= entry ({entry_price})."]
                )
            if target_1 >= entry_price:
                return RiskCheckResult(
                    False, [f"Invalid SHORT target_1 ({target_1}) >= entry ({entry_price})."]
                )
        else:
            if stop_loss >= entry_price:
                return RiskCheckResult(
                    False, [f"Invalid stop loss ({stop_loss}) >= entry ({entry_price})."]
                )
            if target_1 <= entry_price:
                return RiskCheckResult(
                    False, [f"Invalid target_1 ({target_1}) <= entry ({entry_price})."]
                )

        sl_distance = abs(entry_price - stop_loss)
        reward_distance = abs(target_1 - entry_price)
        actual_rr = reward_distance / max(1e-9, sl_distance)
        if actual_rr + 1e-6 < self.config.min_risk_reward_ratio:
            return RiskCheckResult(
                False,
                [
                    f"Risk-to-reward ratio 1:{actual_rr:.2f} below required minimum "
                    f"1:{self.config.min_risk_reward_ratio:.2f}."
                ],
            )

        # Strict fixed-fractional position sizing (never martingale)
        risk_budget_inr = account_equity_inr * self.config.max_risk_per_trade_pct
        step = max(1e-8, float(spec.qty_step))
        min_qty = max(step, float(spec.min_qty))

        # Initial max qty from stop distance before transaction costs
        raw_max_qty = risk_budget_inr / max(1e-9, sl_distance)
        # Also cap notional exposure to available cash
        cash_max_qty = available_cash_inr / max(1e-9, entry_price)
        candidate_max = min(raw_max_qty, cash_max_qty)

        if step >= 1.0:
            qty = float(math.floor(candidate_max / step) * step)
        else:
            steps_count = math.floor((candidate_max + 1e-12) / step)
            qty = round(steps_count * step, 8)

        # Refine downwards until (SL risk + estimated round-trip costs) <= risk_budget AND capital fits
        while qty >= min_qty - 1e-12:
            rt_cost = estimate_round_trip_cost(spec, entry_price, stop_loss, qty)
            total_risk = sl_distance * qty + rt_cost
            required_cap = entry_price * qty + (rt_cost * 0.5)
            if total_risk <= risk_budget_inr + 1e-6 and required_cap <= available_cash_inr + 1e-6:
                lots = int(round(qty / max(1e-9, spec.lot_size))) if spec.lot_size >= 1 else 1
                return RiskCheckResult(
                    approved=True,
                    reasons=[
                        f"Approved {qty:g} units ({trade_symbol}); max risk ₹{total_risk:,.2f} "
                        f"({total_risk / account_equity_inr * 100:.2f}% <= {self.config.max_risk_per_trade_pct * 100:.2f}% cap)."
                    ],
                    recommended_qty=qty,
                    lots=lots,
                    risk_amount_inr=round(total_risk, 2),
                    estimated_round_trip_cost_inr=round(rt_cost, 2),
                    required_capital_inr=round(required_cap, 2),
                    risk_pct_of_equity=round(total_risk / account_equity_inr * 100.0, 3),
                )
            qty = round(qty - step, 8) if step < 1.0 else float(qty - step)

        # Explain exact reason minimum tradable quantity fails risk/capital limit
        min_rt_cost = estimate_round_trip_cost(spec, entry_price, stop_loss, min_qty)
        min_total_risk = sl_distance * min_qty + min_rt_cost
        min_required_cap = entry_price * min_qty + (min_rt_cost * 0.5)
        if min_total_risk > risk_budget_inr:
            reasons.append(
                f"Minimum tradable size ({min_qty:g} {trade_symbol}) SL risk + costs ₹{min_total_risk:,.2f} "
                f"exceeds per-trade risk budget ₹{risk_budget_inr:,.2f} "
                f"({self.config.max_risk_per_trade_pct * 100:.2f}% of ₹{account_equity_inr:,.2f})."
            )
        if min_required_cap > available_cash_inr:
            reasons.append(
                f"Minimum tradable size capital ₹{min_required_cap:,.2f} exceeds available cash ₹{available_cash_inr:,.2f}."
            )
        return RiskCheckResult(
            approved=False,
            reasons=reasons or ["Position size below minimum tradable lot."],
            recommended_qty=0.0,
            lots=0,
            risk_amount_inr=round(min_total_risk, 2),
            estimated_round_trip_cost_inr=round(min_rt_cost, 2),
            required_capital_inr=round(min_required_cap, 2),
            risk_pct_of_equity=round(min_total_risk / account_equity_inr * 100.0, 3),
        )
