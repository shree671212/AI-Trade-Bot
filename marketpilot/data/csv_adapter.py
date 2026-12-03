"""Historical CSV and User-Provided CSV market data adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from marketpilot.data.base import BaseMarketDataAdapter
from marketpilot.models import DataStatus
from marketpilot.utils.time_utils import timeframe_to_minutes
from marketpilot.utils.validation import normalize_ohlcv_dataframe


class HistoricalCSVMarketData(BaseMarketDataAdapter):
    """Loads authorized historical OHLCV datasets from local CSV files."""

    source_name = "HistoricalCSVMarketData"
    data_type = "HISTORICAL_OHLCV"
    historical_or_live = "HISTORICAL"
    permissions_or_restrictions = (
        "AUTHORIZED_HISTORICAL_CSV: Permitted for backtesting, personal research, & PaperBroker."
    )
    update_frequency = "Static / Batch Historical CSV"
    display_status = DataStatus.HISTORICAL_DATA
    paper_trading_permitted = True
    is_simulated = False

    def __init__(
        self,
        csv_dir: str | Path = "data/samples",
        file_map: Optional[Dict[str, str | Path]] = None,
    ) -> None:
        self.csv_dir = Path(csv_dir)
        self.file_map = {k: Path(v) for k, v in (file_map or {}).items()}

    def _resolve_file(self, instrument: str, timeframe: str) -> Path:
        if instrument in self.file_map:
            return self.file_map[instrument]
        candidates = [
            self.csv_dir / f"{instrument.lower()}_{timeframe}.csv",
            self.csv_dir / f"{instrument.lower()}_5m_sample.csv",
            self.csv_dir / f"{instrument.lower()}.csv",
        ]
        for cand in candidates:
            if cand.exists():
                return cand
        raise FileNotFoundError(
            f"No CSV file found for {instrument} ({timeframe}) in {self.csv_dir}"
        )

    def fetch_ohlcv(
        self, instrument: str, timeframe: str = "15m", limit: int = 300
    ) -> pd.DataFrame:
        csv_path = self._resolve_file(instrument, timeframe)
        raw = pd.read_csv(csv_path)
        df = normalize_ohlcv_dataframe(raw)

        tf_min = timeframe_to_minutes(timeframe)
        if len(df) >= 2:
            median_step_min = df["timestamp"].diff().dropna().dt.total_seconds().median() / 60.0
            if median_step_min > 0 and tf_min > median_step_min * 1.2:
                rule = f"{tf_min}min"
                df = (
                    df.set_index("timestamp")
                    .resample(rule, label="left", closed="left")
                    .agg(
                        {
                            "open": "first",
                            "high": "max",
                            "low": "min",
                            "close": "last",
                            "volume": "sum",
                        }
                    )
                    .dropna()
                    .reset_index()
                )
        return df.tail(limit).reset_index(drop=True)


class UserProvidedMarketData(HistoricalCSVMarketData):
    """Loads eligible user-supplied OHLCV CSV exports from data/imports."""

    source_name = "UserProvidedMarketData"
    data_type = "USER_CSV_OHLCV"
    historical_or_live = "HISTORICAL"
    permissions_or_restrictions = (
        "USER_PROVIDED_CSV: Eligible for backtesting, personal analysis, & PaperBroker "
        "assuming user holds data license."
    )
    update_frequency = "User-uploaded CSV"
    display_status = DataStatus.HISTORICAL_DATA
    paper_trading_permitted = True
    is_simulated = False

    def __init__(
        self,
        csv_dir: str | Path = "data/imports",
        file_map: Optional[Dict[str, str | Path]] = None,
    ) -> None:
        super().__init__(csv_dir=csv_dir, file_map=file_map)


# Backward-compatible alias
CSVMarketDataAdapter = HistoricalCSVMarketData
