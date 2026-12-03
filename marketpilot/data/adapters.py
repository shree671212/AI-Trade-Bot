"""Unified export hub for all MarketPilot AI data adapters and source-permission rules."""

from __future__ import annotations

from typing import Tuple

from marketpilot.brokers.coindcx import CoinDCXMarketData
from marketpilot.brokers.mcx import MCXMarketData
from marketpilot.brokers.zerodha import ZerodhaAnalysisAdapter
from marketpilot.data.base import BaseMarketDataAdapter, MarketBundle
from marketpilot.data.csv_adapter import HistoricalCSVMarketData, UserProvidedMarketData
from marketpilot.data.demo_data import DemoMarketData
from marketpilot.models import DataStatus, TradeSignal

APPROVED_PAPER_ADAPTERS = {
    "DemoMarketData",
    "HistoricalCSVMarketData",
    "UserProvidedMarketData",
}

APPROVED_PAPER_STATUSES = {
    DataStatus.DEMO_DATA,
    DataStatus.HISTORICAL_DATA,
}


def validate_paper_source_for_signal(signal: TradeSignal) -> Tuple[bool, str]:
    """Explicitly validate whether a signal's data provenance is permitted in PaperBroker.

    Strictly rejects Zerodha live data, any LIVE DATA feed, ACCESS RESTRICTED,
    or DATA UNAVAILABLE sources. Never falls back silently.
    """
    src = (signal.data_source or "").strip()
    if src == "ZerodhaAnalysisAdapter" or "ZERODHA" in src.upper():
        return False, (
            f"REJECTED BY COMPLIANCE GATE: Signal source '{src}' is Zerodha personal-analysis-only "
            "and is strictly prohibited from PaperBroker / simulated trading."
        )
    if not signal.paper_trading_permitted:
        return False, (
            f"REJECTED BY COMPLIANCE GATE: Source '{src}' ({signal.data_status.value}) "
            "is not authorized for simulated paper trading."
        )
    if signal.data_status not in APPROVED_PAPER_STATUSES:
        return False, (
            f"REJECTED BY SOURCE GATE: Status '{signal.data_status.value}' cannot feed PaperBroker "
            "(only DEMO DATA or authorized HISTORICAL DATA permitted)."
        )
    if src not in APPROVED_PAPER_ADAPTERS:
        return False, (
            f"REJECTED BY SOURCE GATE: Unrecognized paper source '{src}'."
        )
    return True, f"Source '{src}' ({signal.data_status.value}) authorized for PaperBroker simulation."


def validate_paper_source_for_bundle(bundle: MarketBundle) -> Tuple[bool, str]:
    """Check whether a MarketBundle is eligible for PaperBroker / simulated execution."""
    decl = bundle.declaration
    if decl.data_source == "ZerodhaAnalysisAdapter" or "ZERODHA" in decl.data_source.upper():
        return False, "Zerodha live market data cannot enter PaperBroker."
    if not decl.paper_trading_permitted or decl.display_status not in APPROVED_PAPER_STATUSES:
        return False, (
            f"Source '{decl.data_source}' ({decl.display_status.value}) is restricted to Analysis Only."
        )
    if not bundle.validation.is_valid:
        return False, f"Feed invalid ({bundle.validation.status.value})."
    return True, "Authorized for PaperBroker."


__all__ = [
    "APPROVED_PAPER_ADAPTERS",
    "APPROVED_PAPER_STATUSES",
    "BaseMarketDataAdapter",
    "CoinDCXMarketData",
    "DemoMarketData",
    "HistoricalCSVMarketData",
    "MCXMarketData",
    "UserProvidedMarketData",
    "ZerodhaAnalysisAdapter",
    "validate_paper_source_for_bundle",
    "validate_paper_source_for_signal",
]
