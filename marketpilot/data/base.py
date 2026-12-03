"""Base interfaces for MarketPilot AI market data adapters with provenance declarations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from marketpilot.models import (
    AdapterDeclaration,
    DataStatus,
    DataValidationReport,
    OptionContract,
)


@dataclass
class MarketBundle:
    """OHLCV data across timeframes plus explicit provenance declaration and health."""

    instrument: str
    data_source: str
    is_simulated: bool
    frames: Dict[str, pd.DataFrame]
    validation: DataValidationReport
    declaration: AdapterDeclaration
    option_chain: List[OptionContract] = field(default_factory=list)
    spot_price: Optional[float] = None
    market_depth: Optional[Dict[str, object]] = None
    extra_metadata: Dict[str, object] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    @property
    def display_status(self) -> DataStatus:
        return self.declaration.display_status

    @property
    def paper_trading_permitted(self) -> bool:
        return self.declaration.paper_trading_permitted


class BaseMarketDataAdapter(ABC):
    """Abstract read-only market data adapter with mandatory metadata declaration."""

    source_name: str = "BASE"
    data_type: str = "UNKNOWN"
    historical_or_live: str = "DEMO"
    permissions_or_restrictions: str = "UNSPECIFIED"
    update_frequency: str = "On-demand"
    display_status: DataStatus = DataStatus.DATA_UNAVAILABLE
    paper_trading_permitted: bool = False
    is_simulated: bool = False

    @abstractmethod
    def fetch_ohlcv(
        self, instrument: str, timeframe: str = "15m", limit: int = 300
    ) -> pd.DataFrame:
        """Fetch historical/recent OHLCV candles for an instrument and timeframe."""

    def fetch_option_chain(
        self, instrument: str, spot_price: Optional[float] = None
    ) -> List[OptionContract]:
        """Fetch option chain snapshot for index derivatives if supported."""
        return []

    def declare_metadata(
        self,
        instrument: str,
        timestamp=None,
        freshness: str = "DEMO",
        error_status: Optional[str] = None,
        status_override: Optional[DataStatus] = None,
        paper_permitted_override: Optional[bool] = None,
    ) -> AdapterDeclaration:
        return AdapterDeclaration(
            data_source=self.source_name,
            instrument=instrument,
            data_type=self.data_type,
            timestamp=timestamp,
            timezone="Asia/Kolkata",
            historical_or_live=self.historical_or_live,
            permissions_or_restrictions=self.permissions_or_restrictions,
            update_frequency=self.update_frequency,
            freshness=freshness,
            error_status=error_status,
            display_status=status_override or self.display_status,
            paper_trading_permitted=(
                self.paper_trading_permitted
                if paper_permitted_override is None
                else paper_permitted_override
            ),
        )

    def health_check(self) -> Dict[str, str]:
        return {
            "adapter": self.source_name,
            "status": "READY",
            "display_status": self.display_status.value,
            "paper_trading_permitted": str(self.paper_trading_permitted),
            "permissions": self.permissions_or_restrictions,
        }
