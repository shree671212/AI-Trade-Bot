"""Dedicated MCX Crude Oil market-data adapter with strict contract & compliance rules.

- Supports MCX CRUDEOIL (100 bbl) and CRUDEOILM (Crude Oil Mini, 10 bbl) specifications.
- Never substitutes international WTI/Brent benchmarks as if they were MCX INR contracts.
- Uses ZerodhaAnalysisAdapter ONLY for authorized Personal Analysis when configured;
  never routes live MCX data into PaperBroker.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import pandas as pd

from marketpilot.brokers.zerodha import ZerodhaAnalysisAdapter
from marketpilot.data.base import BaseMarketDataAdapter
from marketpilot.models import DataStatus, InstrumentSpec


@dataclass(frozen=True)
class MCXContractSpec:
    symbol: str
    description: str
    lot_size_barrels: int
    tick_size_inr: float
    expiry_rule: str
    trading_hours_ist: str
    settlement: str = "Cash Settled (MCX India)"


class MCXMarketData(BaseMarketDataAdapter):
    """Authorized MCX Crude Oil contract adapter (CRUDEOIL / CRUDEOILM)."""

    source_name = "MCXMarketData"
    data_type = "MCX_COMMODITY_FUTURES"
    historical_or_live = "LIVE"
    permissions_or_restrictions = (
        "MCX_AUTHORIZED_ONLY: Uses authorized MCX feed (via personal Kite Connect when enabled). "
        "Never substitutes WTI/Brent benchmarks; barred from PaperBroker."
    )
    update_frequency = "15m / 1h MCX session (09:00-23:30 IST Mon-Fri)"
    display_status = DataStatus.ACCESS_RESTRICTED
    paper_trading_permitted = False
    is_simulated = False

    CONTRACTS = {
        "CRUDEOIL": MCXContractSpec(
            symbol="CRUDEOIL",
            description="MCX Crude Oil Standard Futures",
            lot_size_barrels=100,
            tick_size_inr=1.0,
            expiry_rule="Monthly (~19th/20th calendar day, or prior trading day)",
            trading_hours_ist="09:00–23:30 IST Mon–Fri (seasonal 23:55)",
        ),
        "CRUDEOILM": MCXContractSpec(
            symbol="CRUDEOILM",
            description="MCX Crude Oil Mini Futures",
            lot_size_barrels=10,
            tick_size_inr=1.0,
            expiry_rule="Monthly (~19th/20th calendar day, or prior trading day)",
            trading_hours_ist="09:00–23:30 IST Mon–Fri (seasonal 23:55)",
        ),
    }

    def __init__(
        self,
        zerodha_adapter: Optional[ZerodhaAnalysisAdapter] = None,
        instrument_spec: Optional[InstrumentSpec] = None,
    ) -> None:
        self.zerodha_adapter = zerodha_adapter
        self.instrument_spec = instrument_spec

    @property
    def contract_spec(self) -> MCXContractSpec:
        sym = (
            self.instrument_spec.mcx_contract_symbol
            if self.instrument_spec and self.instrument_spec.mcx_contract_symbol
            else "CRUDEOILM"
        )
        return self.CONTRACTS.get(sym, self.CONTRACTS["CRUDEOILM"])

    @property
    def effective_status(self) -> DataStatus:
        if self.zerodha_adapter and self.zerodha_adapter.is_analysis_authorized:
            return DataStatus.LIVE_DATA
        return DataStatus.ACCESS_RESTRICTED

    def fetch_ohlcv(
        self, instrument: str = "CRUDEOIL", timeframe: str = "15m", limit: int = 300
    ) -> pd.DataFrame:
        if instrument != "CRUDEOIL":
            raise ValueError(f"MCXMarketData handles CRUDEOIL only, got {instrument}")
        if not (self.zerodha_adapter and self.zerodha_adapter.is_analysis_authorized):
            raise PermissionError(
                "MCX live data unavailable/restricted: configure authorized Kite MCX personal-analysis "
                "credentials or switch MCX module to DEMO / HISTORICAL CSV mode. "
                "International WTI/Brent benchmarks are NOT substituted."
            )
        return self.zerodha_adapter.fetch_ohlcv("CRUDEOIL", timeframe=timeframe, limit=limit)

    def fetch_contract_metadata(self) -> Dict[str, Any]:
        spec = self.contract_spec
        meta: Dict[str, Any] = {
            "contract": spec.symbol,
            "description": spec.description,
            "lot_size_barrels": spec.lot_size_barrels,
            "tick_size_inr": spec.tick_size_inr,
            "expiry_rule": spec.expiry_rule,
            "trading_hours_ist": spec.trading_hours_ist,
            "settlement": spec.settlement,
            "active_expiry": "UNKNOWN (Offline / Unconnected)",
            "open_interest": None,
            "benchmark_note": "Strictly MCX INR contract; WTI/Brent benchmarks not substituted.",
        }
        if self.zerodha_adapter and self.zerodha_adapter.is_analysis_authorized:
            try:
                master = self.zerodha_adapter.fetch_instruments_master("MCX")
                m = master[
                    (master["name"] == spec.symbol) & (master["instrument_type"] == "FUT")
                ].sort_values("expiry")
                if not m.empty:
                    top = m.iloc[0]
                    meta["active_expiry"] = str(top["expiry"])
                    meta["tradingsymbol"] = str(top["tradingsymbol"])
                    q = self.zerodha_adapter.fetch_quotes([f"MCX:{top['tradingsymbol']}"])
                    q_row = q.get(f"MCX:{top['tradingsymbol']}", {})
                    meta["open_interest"] = q_row.get("oi")
                    meta["volume"] = q_row.get("volume")
            except Exception as exc:
                meta["metadata_warning"] = str(exc)
        return meta

    def health_check(self) -> Dict[str, str]:
        return {
            "adapter": self.source_name,
            "contract": self.contract_spec.symbol,
            "status": (
                "AUTHORIZED_MCX_ANALYSIS"
                if self.effective_status == DataStatus.LIVE_DATA
                else "ACCESS_RESTRICTED (Use DEMO/HISTORICAL CSV for simulation)"
            ),
            "display_status": self.effective_status.value,
            "paper_trading_permitted": "False",
        }
