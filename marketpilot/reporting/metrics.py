"""Performance analytics: win rate, profit factor, max drawdown, R-multiple, and reports."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from marketpilot.models import PaperTrade


@dataclass
class PerformanceSummary:
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate_pct: float
    profit_factor: float
    gross_pnl_inr: float
    total_costs_inr: float
    net_pnl_inr: float
    average_r_multiple: float
    max_drawdown_inr: float
    max_drawdown_pct: float
    expectancy_inr: float


def compute_performance_summary(
    trades: List[PaperTrade], initial_capital_inr: float
) -> PerformanceSummary:
    if not trades:
        return PerformanceSummary(
            total_trades=0,
            winning_trades=0,
            losing_trades=0,
            win_rate_pct=0.0,
            profit_factor=0.0,
            gross_pnl_inr=0.0,
            total_costs_inr=0.0,
            net_pnl_inr=0.0,
            average_r_multiple=0.0,
            max_drawdown_inr=0.0,
            max_drawdown_pct=0.0,
            expectancy_inr=0.0,
        )

    ordered = sorted(trades, key=lambda t: t.exit_timestamp)
    net_pnls = np.array([t.net_pnl_inr for t in ordered], dtype=float)
    gross_pnls = np.array([t.gross_pnl_inr for t in ordered], dtype=float)
    costs = np.array([t.total_costs_inr for t in ordered], dtype=float)
    r_mults = np.array([t.r_multiple for t in ordered], dtype=float)

    wins = net_pnls[net_pnls > 0]
    losses = net_pnls[net_pnls < 0]
    win_rate = float(len(wins) / len(net_pnls) * 100.0)

    sum_wins = float(np.sum(wins)) if len(wins) else 0.0
    sum_losses = float(np.abs(np.sum(losses))) if len(losses) else 0.0
    if sum_losses > 0:
        profit_factor = round(sum_wins / sum_losses, 2)
    elif sum_wins > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    # Equity curve & drawdown
    equity_curve = initial_capital_inr + np.cumsum(net_pnls)
    equity_with_start = np.insert(equity_curve, 0, initial_capital_inr)
    running_peak = np.maximum.accumulate(equity_with_start)
    dd_inr = running_peak - equity_with_start
    dd_pct = np.where(running_peak > 0, dd_inr / running_peak * 100.0, 0.0)

    return PerformanceSummary(
        total_trades=len(ordered),
        winning_trades=int(len(wins)),
        losing_trades=int(len(losses)),
        win_rate_pct=round(win_rate, 2),
        profit_factor=profit_factor,
        gross_pnl_inr=round(float(np.sum(gross_pnls)), 2),
        total_costs_inr=round(float(np.sum(costs)), 2),
        net_pnl_inr=round(float(np.sum(net_pnls)), 2),
        average_r_multiple=round(float(np.mean(r_mults)), 2),
        max_drawdown_inr=round(float(np.max(dd_inr)), 2),
        max_drawdown_pct=round(float(np.max(dd_pct)), 2),
        expectancy_inr=round(float(np.mean(net_pnls)), 2),
    )


def strategy_breakdown(trades: List[PaperTrade]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame(
            columns=["strategy", "trades", "wins", "win_rate_pct", "net_pnl_inr", "avg_r"]
        )
    grouped: Dict[str, List[PaperTrade]] = defaultdict(list)
    for t in trades:
        grouped[t.strategy_name].append(t)

    rows: List[Dict[str, Any]] = []
    for strat, items in grouped.items():
        wins = sum(1 for t in items if t.net_pnl_inr > 0)
        net = sum(t.net_pnl_inr for t in items)
        avg_r = float(np.mean([t.r_multiple for t in items]))
        rows.append(
            {
                "strategy": strat,
                "trades": len(items),
                "wins": wins,
                "win_rate_pct": round(wins / len(items) * 100.0, 2),
                "net_pnl_inr": round(net, 2),
                "avg_r": round(avg_r, 2),
            }
        )
    return pd.DataFrame(rows)


def daily_performance_report(trades: List[PaperTrade]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame(
            columns=["date", "trades", "wins", "gross_pnl_inr", "costs_inr", "net_pnl_inr"]
        )
    grouped: Dict[str, List[PaperTrade]] = defaultdict(list)
    for t in trades:
        day = t.exit_timestamp.strftime("%Y-%m-%d")
        grouped[day].append(t)

    rows = []
    for day in sorted(grouped.keys(), reverse=True):
        items = grouped[day]
        rows.append(
            {
                "date": day,
                "trades": len(items),
                "wins": sum(1 for t in items if t.net_pnl_inr > 0),
                "gross_pnl_inr": round(sum(t.gross_pnl_inr for t in items), 2),
                "costs_inr": round(sum(t.total_costs_inr for t in items), 2),
                "net_pnl_inr": round(sum(t.net_pnl_inr for t in items), 2),
            }
        )
    return pd.DataFrame(rows)
