"""Core domain models for MarketPilot AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


class Direction(str, Enum):
    CALL = "CALL"
    PUT = "PUT"
    LONG = "LONG"
    SHORT = "SHORT"
    NO_TRADE = "NO TRADE"


class MarketTrend(str, Enum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    SIDEWAYS = "SIDEWAYS"
    HIGH_VOLATILITY = "HIGH_VOLATILITY"
    UNKNOWN = "UNKNOWN"


class FeedStatus(str, Enum):
    HEALTHY = "HEALTHY"
    STALE = "STALE"
    MISSING_DATA = "MISSING_DATA"
    UNAVAILABLE = "UNAVAILABLE"
    DEMO = "DEMO"
    ACCESS_RESTRICTED = "ACCESS_RESTRICTED"


class DataStatus(str, Enum):
    """Explicit user-facing data classification status."""

    LIVE_DATA = "LIVE DATA"
    HISTORICAL_DATA = "HISTORICAL DATA"
    DEMO_DATA = "DEMO DATA"
    DATA_UNAVAILABLE = "DATA UNAVAILABLE"
    ACCESS_RESTRICTED = "ACCESS RESTRICTED"


class PositionStatus(str, Enum):
    OPEN = "OPEN"
    CLOSED = "CLOSED"


@dataclass(frozen=True)
class AdapterDeclaration:
    """Mandatory provenance & permissions declaration attached to every data adapter output."""

    data_source: str
    instrument: str
    data_type: str
    timestamp: Optional[datetime]
    timezone: str
    historical_or_live: str  # "DEMO" | "HISTORICAL" | "LIVE"
    permissions_or_restrictions: str
    update_frequency: str
    freshness: str  # "DEMO" | "HISTORICAL" | "FRESH" | "STALE" | "UNAVAILABLE"
    error_status: Optional[str]
    display_status: DataStatus
    paper_trading_permitted: bool


@dataclass(frozen=True)
class TradingHoursSpec:
    days: List[int]  # 0=Monday ... 6=Sunday
    open_time: str   # "HH:MM" in IST
    close_time: str  # "HH:MM" in IST


@dataclass(frozen=True)
class CostConfig:
    brokerage_per_order_inr: float = 20.0
    stt_sell_pct: float = 0.0
    ctt_sell_pct: float = 0.0
    exchange_txn_pct: float = 0.0
    sebi_turnover_pct: float = 0.000001
    gst_pct: float = 0.18
    stamp_duty_buy_pct: float = 0.0
    maker_taker_fee_pct: float = 0.0
    gst_on_fee_pct: float = 0.0
    tds_sell_pct: float = 0.0
    slippage_bps: float = 10.0


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    display_name: str
    exchange: str
    derivatives_exchange: str
    instrument_type: str
    quote_currency: str
    lot_size: float
    min_qty: float
    qty_step: float
    tick_size: float
    supported_directions: List[str]
    supported_order_types: List[str]
    trading_hours: TradingHoursSpec
    costs: CostConfig
    kite_spot_symbol: Optional[str] = None
    kite_instrument_token: Optional[int] = None
    coindcx_market: Optional[str] = None
    coindcx_pair: Optional[str] = None
    mcx_contract_symbol: Optional[str] = None


@dataclass
class OptionContract:
    underlying: str
    expiry: str
    strike: float
    option_type: str  # "CE" or "PE"
    tradingsymbol: str
    ltp: Optional[float]
    bid: Optional[float]
    ask: Optional[float]
    oi: Optional[int]
    oi_change: Optional[int]
    volume: Optional[int]
    iv: Optional[float]
    delta: Optional[float]
    gamma: Optional[float]
    theta: Optional[float]
    vega: Optional[float]
    lot_size: int
    is_simulated: bool = True
    data_source: str = "DEMO_SAMPLE"

    @property
    def spread_pct(self) -> float:
        if self.bid is None or self.ask is None or self.bid <= 0 or self.ask <= 0:
            return 100.0
        mid = (self.bid + self.ask) / 2.0
        if mid <= 0:
            return 100.0
        return max(0.0, (self.ask - self.bid) / mid * 100.0)


@dataclass
class OptionIdea:
    contract: OptionContract
    action: str  # "CALL" or "PUT"
    entry_low: float
    entry_high: float
    stop_loss_premium: float
    target_1_premium: float
    target_2_premium: float
    rationale: List[str]
    warnings: List[str] = field(default_factory=list)


@dataclass
class DataValidationReport:
    is_valid: bool
    status: FeedStatus
    issues: List[str] = field(default_factory=list)
    latest_timestamp: Optional[datetime] = None
    age_seconds: Optional[float] = None
    bar_count: int = 0
    missing_bars_detected: int = 0


@dataclass
class TradeSignal:
    signal_id: str
    instrument: str
    direction: Direction
    entry_low: Optional[float]
    entry_high: Optional[float]
    entry_price: Optional[float]
    stop_loss: Optional[float]
    target_1: Optional[float]
    target_2: Optional[float]
    risk_reward_ratio: float
    confidence_score: float  # Heuristic score 0-100; NOT probability of profit
    strategy_name: str
    strategy_reasons: List[str]
    market_trend: MarketTrend
    signal_timestamp: datetime
    invalidation_conditions: List[str]
    timeframe: str = "15m"
    data_source: str = "DemoMarketData"
    data_status: DataStatus = DataStatus.DEMO_DATA
    paper_trading_permitted: bool = True
    mode_label: str = "PAPER / SIMULATED"
    is_simulated: bool = True
    ml_regime: Optional[str] = None
    ml_quality_score: Optional[float] = None
    ml_disclaimer: str = (
        "Confidence & ML scores reflect historical indicator alignment only; "
        "not guaranteed probabilities of profit."
    )
    option_idea: Optional[OptionIdea] = None
    indicator_readings: Dict[str, Any] = field(default_factory=dict)
    sub_strategy_scores: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_actionable(self) -> bool:
        return self.direction != Direction.NO_TRADE


@dataclass
class CostBreakdown:
    brokerage: float
    exchange_charges: float
    taxes_and_duties: float
    gst: float
    slippage_estimate: float
    tds_note: float = 0.0

    @property
    def total_cost(self) -> float:
        return (
            self.brokerage
            + self.exchange_charges
            + self.taxes_and_duties
            + self.gst
            + self.slippage_estimate
        )


@dataclass
class RiskCheckResult:
    approved: bool
    reasons: List[str]
    recommended_qty: float = 0.0
    lots: int = 0
    risk_amount_inr: float = 0.0
    estimated_round_trip_cost_inr: float = 0.0
    required_capital_inr: float = 0.0
    risk_pct_of_equity: float = 0.0


@dataclass
class PaperPosition:
    position_id: str
    signal_id: str
    instrument: str
    trade_symbol: str
    direction: str
    strategy_name: str
    quantity: float
    entry_price: float
    stop_loss: float
    target_1: float
    target_2: float
    entry_timestamp: datetime
    entry_cost_inr: float
    risk_amount_inr: float
    status: PositionStatus = PositionStatus.OPEN
    current_price: float = 0.0
    unrealized_pnl_inr: float = 0.0
    target_1_hit: bool = False
    is_simulated: bool = True
    data_source: str = "DemoMarketData"
    notes: str = "PAPER / SIMULATED"


@dataclass
class PaperTrade:
    trade_id: str
    position_id: str
    signal_id: str
    instrument: str
    trade_symbol: str
    direction: str
    strategy_name: str
    quantity: float
    entry_price: float
    exit_price: float
    stop_loss: float
    target_1: float
    target_2: float
    entry_timestamp: datetime
    exit_timestamp: datetime
    exit_reason: str
    gross_pnl_inr: float
    total_costs_inr: float
    net_pnl_inr: float
    risk_amount_inr: float
    r_multiple: float
    is_simulated: bool = True
    data_source: str = "DemoMarketData"
