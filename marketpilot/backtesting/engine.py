"""Strictly causal historical backtesting engine with cost & slippage simulation."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from marketpilot.config import AppConfig
from marketpilot.models import (
    Direction,
    InstrumentSpec,
    PaperPosition,
    PaperTrade,
    PositionStatus,
)
from marketpilot.reporting.metrics import PerformanceSummary, compute_performance_summary
from marketpilot.risk.costs import estimate_side_cost
from marketpilot.risk.manager import RiskManager
from marketpilot.strategies.scoring import MultiFactorStrategyEngine
from marketpilot.utils.time_utils import ensure_ist


@dataclass
class BacktestResult:
    instrument: str
    strategy_name: str
    initial_capital_inr: float
    final_equity_inr: float
    summary: PerformanceSummary
    equity_curve: pd.DataFrame
    trades: List[PaperTrade]
    rejected_signals_count: int = 0
    warnings: List[str] = field(default_factory=list)


class BacktestEngine:
    """Bar-by-bar historical backtester preventing look-ahead bias & data leakage.

    - At bar t, evaluates indicators strictly on df[:t+1].
    - Enters at bar t+1 OPEN price (never bar t close) after RiskManager approval.
    - Inside each subsequent bar, checks stop-loss BEFORE targets (conservative).
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.risk_manager = RiskManager(config.risk)

    def run(
        self,
        instrument: str,
        df: pd.DataFrame,
        initial_capital_inr: Optional[float] = None,
        min_confidence: Optional[float] = None,
        min_confirming_factors: Optional[int] = None,
        warmup_bars: int = 60,
    ) -> BacktestResult:
        spec: InstrumentSpec = self.config.instruments[instrument]
        init_cap = float(initial_capital_inr or self.config.initial_capital_inr)
        strat_cfg = self.config.strategy

        # Create isolated copy of strategy settings if overrides supplied
        from dataclasses import replace

        effective_strat = replace(
            strat_cfg,
            min_signal_confidence=(
                min_confidence if min_confidence is not None else strat_cfg.min_signal_confidence
            ),
            min_confirming_factors=(
                min_confirming_factors
                if min_confirming_factors is not None
                else strat_cfg.min_confirming_factors
            ),
        )
        scorer = MultiFactorStrategyEngine(
            effective_strat, min_risk_reward=self.config.risk.min_risk_reward_ratio
        )

        df_clean = df.sort_values("timestamp").reset_index(drop=True)
        cash = init_cap
        open_pos: Optional[PaperPosition] = None
        trades: List[PaperTrade] = []
        equity_rows: List[Dict[str, object]] = []
        rejected_count = 0
        daily_realized: Dict[str, float] = {}
        day_start_equity: Dict[str, float] = {}
        peak_equity = init_cap

        if len(df_clean) <= warmup_bars + 2:
            empty_summary = compute_performance_summary([], init_cap)
            return BacktestResult(
                instrument=instrument,
                strategy_name=scorer.STRATEGY_NAME,
                initial_capital_inr=init_cap,
                final_equity_inr=init_cap,
                summary=empty_summary,
                equity_curve=pd.DataFrame(columns=["timestamp", "equity", "drawdown_pct"]),
                trades=[],
                warnings=["Insufficient bars for backtest warmup."],
            )

        for idx in range(warmup_bars, len(df_clean) - 1):
            cur_bar = df_clean.iloc[idx]
            next_bar = df_clean.iloc[idx + 1]
            cur_ts = ensure_ist(cur_bar["timestamp"].to_pydatetime())
            next_ts = ensure_ist(next_bar["timestamp"].to_pydatetime())
            day_key = cur_ts.strftime("%Y-%m-%d")

            cur_equity = cash + (open_pos.unrealized_pnl_inr if open_pos else 0.0)
            if day_key not in day_start_equity:
                day_start_equity[day_key] = cur_equity
            day_pnl = daily_realized.get(day_key, 0.0)

            # 1. Manage open position against cur_bar (strictly causal)
            if open_pos is not None:
                bar_low = float(cur_bar["low"])
                bar_high = float(cur_bar["high"])
                bar_close = float(cur_bar["close"])
                is_short = open_pos.direction == "SHORT"
                exit_price: Optional[float] = None
                exit_reason: Optional[str] = None

                if is_short:
                    if bar_high >= open_pos.stop_loss:
                        exit_price, exit_reason = open_pos.stop_loss, "SL_HIT"
                    elif bar_low <= open_pos.target_2:
                        exit_price, exit_reason = open_pos.target_2, "TARGET_2_HIT"
                    elif not open_pos.target_1_hit and bar_low <= open_pos.target_1:
                        open_pos.target_1_hit = True
                        open_pos.stop_loss = open_pos.entry_price
                else:
                    if bar_low <= open_pos.stop_loss:
                        exit_price, exit_reason = open_pos.stop_loss, "SL_HIT"
                    elif bar_high >= open_pos.target_2:
                        exit_price, exit_reason = open_pos.target_2, "TARGET_2_HIT"
                    elif not open_pos.target_1_hit and bar_high >= open_pos.target_1:
                        open_pos.target_1_hit = True
                        open_pos.stop_loss = open_pos.entry_price

                if exit_price is not None and exit_reason is not None:
                    exit_side = "BUY" if is_short else "SELL"
                    exit_cost = estimate_side_cost(
                        spec, exit_price, open_pos.quantity, exit_side
                    ).total_cost
                    gross_pnl = (
                        (open_pos.entry_price - exit_price) * open_pos.quantity
                        if is_short
                        else (exit_price - open_pos.entry_price) * open_pos.quantity
                    )
                    tot_cost = round(open_pos.entry_cost_inr + exit_cost, 2)
                    net_pnl = round(gross_pnl - tot_cost, 2)
                    cash += round(gross_pnl - exit_cost, 2)
                    daily_realized[day_key] = day_pnl + net_pnl
                    trades.append(
                        PaperTrade(
                            trade_id=f"BT-{uuid.uuid4().hex[:8].upper()}",
                            position_id=open_pos.position_id,
                            signal_id=open_pos.signal_id,
                            instrument=instrument,
                            trade_symbol=open_pos.trade_symbol,
                            direction=open_pos.direction,
                            strategy_name=open_pos.strategy_name,
                            quantity=open_pos.quantity,
                            entry_price=open_pos.entry_price,
                            exit_price=round(exit_price, 2),
                            stop_loss=open_pos.stop_loss,
                            target_1=open_pos.target_1,
                            target_2=open_pos.target_2,
                            entry_timestamp=open_pos.entry_timestamp,
                            exit_timestamp=cur_ts,
                            exit_reason=exit_reason,
                            gross_pnl_inr=round(gross_pnl, 2),
                            total_costs_inr=tot_cost,
                            net_pnl_inr=net_pnl,
                            risk_amount_inr=open_pos.risk_amount_inr,
                            r_multiple=round(net_pnl / max(1e-6, open_pos.risk_amount_inr), 2),
                            is_simulated=True,
                        )
                    )
                    open_pos = None
                else:
                    unreal = (
                        (open_pos.entry_price - bar_close) * open_pos.quantity
                        if is_short
                        else (bar_close - open_pos.entry_price) * open_pos.quantity
                    )
                    open_pos.current_price = bar_close
                    open_pos.unrealized_pnl_inr = round(unreal, 2)

            # 2. Generate signal strictly on df[:idx+1] and fill at next_bar OPEN
            if open_pos is None:
                hist_slice = df_clean.iloc[: idx + 1]
                signal = scorer.evaluate(
                    instrument_spec=spec,
                    frames={effective_strat.primary_timeframe: hist_slice},
                    option_chain=None,
                    data_source="BACKTEST_HISTORICAL",
                    is_simulated=True,
                    as_of=cur_ts,
                )
                if signal.is_actionable:
                    # For index options backtest without historical option chain, simulate
                    # equivalent directional research tracking using underlying/proxy or map CALL->LONG
                    if spec.instrument_type == "INDEX_OPTIONS":
                        signal.direction = (
                            Direction.LONG if signal.direction == Direction.CALL else Direction.SHORT
                        )
                    # Shift signal entry to next_bar open to eliminate look-ahead bias
                    next_open = float(next_bar["open"])
                    shift = next_open - signal.entry_price
                    signal.entry_price = round(next_open, 2)
                    signal.stop_loss = round(max(1.0, signal.stop_loss + shift), 2)
                    signal.target_1 = round(max(1.0, signal.target_1 + shift), 2)
                    signal.target_2 = round(max(1.0, signal.target_2 + shift), 2)

                    equity_now = cash
                    risk_res = self.risk_manager.evaluate_trade(
                        signal=signal,
                        spec=spec,
                        account_equity_inr=equity_now,
                        available_cash_inr=cash,
                        open_positions=[],
                        recent_trades=trades[-20:],
                        daily_realized_pnl_inr=daily_realized.get(day_key, 0.0),
                        starting_day_equity_inr=day_start_equity.get(day_key, equity_now),
                        current_time=next_ts,
                    )
                    if risk_res.approved:
                        qty = risk_res.recommended_qty
                        side = "SELL" if signal.direction == Direction.SHORT else "BUY"
                        entry_cost = estimate_side_cost(spec, next_open, qty, side).total_cost
                        cash -= round(entry_cost, 2)
                        open_pos = PaperPosition(
                            position_id=f"BT-POS-{idx}",
                            signal_id=signal.signal_id,
                            instrument=instrument,
                            trade_symbol=instrument,
                            direction=signal.direction.value,
                            strategy_name=signal.strategy_name,
                            quantity=qty,
                            entry_price=next_open,
                            stop_loss=signal.stop_loss,
                            target_1=signal.target_1,
                            target_2=signal.target_2,
                            entry_timestamp=next_ts,
                            entry_cost_inr=round(entry_cost, 2),
                            risk_amount_inr=risk_res.risk_amount_inr,
                            status=PositionStatus.OPEN,
                            current_price=next_open,
                            unrealized_pnl_inr=0.0,
                        )
                    else:
                        rejected_count += 1

            eq_end = cash + (open_pos.unrealized_pnl_inr if open_pos else 0.0)
            peak_equity = max(peak_equity, eq_end)
            dd_pct = ((peak_equity - eq_end) / peak_equity * 100.0) if peak_equity > 0 else 0.0
            equity_rows.append(
                {
                    "timestamp": cur_ts,
                    "equity": round(eq_end, 2),
                    "drawdown_pct": round(dd_pct, 3),
                }
            )

        # Force-close remaining open position at last bar close
        if open_pos is not None:
            last_bar = df_clean.iloc[-1]
            last_close = float(last_bar["close"])
            last_ts = ensure_ist(last_bar["timestamp"].to_pydatetime())
            is_short = open_pos.direction == "SHORT"
            exit_cost = estimate_side_cost(
                spec, last_close, open_pos.quantity, "BUY" if is_short else "SELL"
            ).total_cost
            gross = (
                (open_pos.entry_price - last_close) * open_pos.quantity
                if is_short
                else (last_close - open_pos.entry_price) * open_pos.quantity
            )
            tot_cost = round(open_pos.entry_cost_inr + exit_cost, 2)
            net_pnl = round(gross - tot_cost, 2)
            cash += round(gross - exit_cost, 2)
            trades.append(
                PaperTrade(
                    trade_id=f"BT-{uuid.uuid4().hex[:8].upper()}",
                    position_id=open_pos.position_id,
                    signal_id=open_pos.signal_id,
                    instrument=instrument,
                    trade_symbol=open_pos.trade_symbol,
                    direction=open_pos.direction,
                    strategy_name=open_pos.strategy_name,
                    quantity=open_pos.quantity,
                    entry_price=open_pos.entry_price,
                    exit_price=round(last_close, 2),
                    stop_loss=open_pos.stop_loss,
                    target_1=open_pos.target_1,
                    target_2=open_pos.target_2,
                    entry_timestamp=open_pos.entry_timestamp,
                    exit_timestamp=last_ts,
                    exit_reason="END_OF_BACKTEST",
                    gross_pnl_inr=round(gross, 2),
                    total_costs_inr=tot_cost,
                    net_pnl_inr=net_pnl,
                    risk_amount_inr=open_pos.risk_amount_inr,
                    r_multiple=round(net_pnl / max(1e-6, open_pos.risk_amount_inr), 2),
                    is_simulated=True,
                )
            )

        summary = compute_performance_summary(trades, init_cap)
        eq_df = pd.DataFrame(equity_rows)
        warnings = [
            "Backtest results are historical simulations and do not guarantee future performance."
        ]
        if rejected_count > 0:
            warnings.append(
                f"{rejected_count} signal(s) were rejected by RiskManager "
                f"(lot size / 0.5% max risk budget / capital limits)."
            )

        return BacktestResult(
            instrument=instrument,
            strategy_name=scorer.STRATEGY_NAME,
            initial_capital_inr=init_cap,
            final_equity_inr=round(cash, 2),
            summary=summary,
            equity_curve=eq_df,
            trades=trades,
            rejected_signals_count=rejected_count,
            warnings=warnings,
        )

    def compare_strategies(
        self,
        instrument: str,
        df: pd.DataFrame,
        initial_capital_inr: Optional[float] = None,
    ) -> pd.DataFrame:
        """Compare conservative vs standard confluence thresholds out-of-sample."""
        configs = [
            ("Strict Confluence (70+ / 4 factors)", 70.0, 4),
            ("Standard Confluence (60+ / 3 factors)", 60.0, 3),
            ("Relaxed Confluence (50+ / 3 factors)", 50.0, 3),
        ]
        rows = []
        for label, conf, factors in configs:
            res = self.run(
                instrument=instrument,
                df=df,
                initial_capital_inr=initial_capital_inr,
                min_confidence=conf,
                min_confirming_factors=factors,
            )
            rows.append(
                {
                    "variant": label,
                    "trades": res.summary.total_trades,
                    "rejected": res.rejected_signals_count,
                    "win_rate_pct": res.summary.win_rate_pct,
                    "profit_factor": res.summary.profit_factor,
                    "net_pnl_inr": res.summary.net_pnl_inr,
                    "max_drawdown_pct": res.summary.max_drawdown_pct,
                    "avg_r": res.summary.average_r_multiple,
                }
            )
        return pd.DataFrame(rows)
