"""Unified market data service enforcing strict Analysis-Only vs Paper-Trading separation."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd

from marketpilot.brokers.coindcx import CoinDCXMarketData
from marketpilot.brokers.mcx import MCXMarketData
from marketpilot.brokers.zerodha import ZerodhaAnalysisAdapter
from marketpilot.config import AppConfig
from marketpilot.data.base import BaseMarketDataAdapter, MarketBundle
from marketpilot.data.csv_adapter import HistoricalCSVMarketData, UserProvidedMarketData
from marketpilot.data.demo_data import DemoMarketDataAdapter
from marketpilot.models import DataStatus, DataValidationReport, FeedStatus
from marketpilot.utils.validation import normalize_ohlcv_dataframe, validate_ohlcv

logger = logging.getLogger("marketpilot.data.market_service")


class MarketDataService:
    """Fetches multi-timeframe market data with strict provenance & zero silent fallbacks."""

    def __init__(
        self,
        config: AppConfig,
        demo_adapter: Optional[DemoMarketDataAdapter] = None,
        csv_adapter: Optional[HistoricalCSVMarketData] = None,
        user_csv_adapter: Optional[UserProvidedMarketData] = None,
        zerodha_adapter: Optional[ZerodhaAnalysisAdapter] = None,
        coindcx_adapter: Optional[CoinDCXMarketData] = None,
        mcx_adapter: Optional[MCXMarketData] = None,
    ) -> None:
        self.config = config
        self.demo_adapter = demo_adapter or DemoMarketDataAdapter()
        self.csv_adapter = csv_adapter or HistoricalCSVMarketData(
            csv_dir=config.historical_csv_dir
        )
        self.user_csv_adapter = user_csv_adapter or UserProvidedMarketData(
            csv_dir=config.user_csv_dir
        )
        self.zerodha_adapter = zerodha_adapter or ZerodhaAnalysisAdapter(
            api_key=config.credentials.kite_api_key,
            access_token=config.credentials.kite_access_token,
            instruments=config.instruments,
            personal_analysis_only=config.credentials.zerodha_personal_analysis_only,
        )
        btc_spec = config.instruments.get("BTCINR")
        self.coindcx_adapter = coindcx_adapter or CoinDCXMarketData(
            api_key=config.credentials.coindcx_api_key,
            api_secret=config.credentials.coindcx_api_secret,
            default_market=(btc_spec.coindcx_market if btc_spec and btc_spec.coindcx_market else "BTCINR"),
            default_pair=(btc_spec.coindcx_pair if btc_spec and btc_spec.coindcx_pair else "I-BTC_INR"),
        )
        self.mcx_adapter = mcx_adapter or MCXMarketData(
            zerodha_adapter=self.zerodha_adapter,
            instrument_spec=config.instruments.get("CRUDEOIL"),
        )

    def _select_adapter(self, instrument: str, mode: str) -> BaseMarketDataAdapter:
        m = mode.strip().upper()
        if m == "DEMO":
            return self.demo_adapter
        if m in {"CSV", "HISTORICAL_CSV"}:
            return self.csv_adapter
        if m == "USER_CSV":
            return self.user_csv_adapter
        if m in {"LIVE", "LIVE_ANALYSIS"}:
            if instrument == "BTCINR":
                return self.coindcx_adapter
            if instrument == "CRUDEOIL":
                return self.mcx_adapter
            return self.zerodha_adapter
        raise ValueError(f"Unknown market data mode '{mode}'")

    def fetch_paper_bundle(
        self,
        instrument: str,
        timeframes: Optional[List[str]] = None,
        limit: int = 300,
        paper_mode: Optional[str] = None,
        reference_time: Optional[datetime] = None,
    ) -> MarketBundle:
        """Fetch dataset strictly for PaperBroker (DEMO / HISTORICAL_CSV / USER_CSV only).

        Any attempt to request LIVE / Zerodha data on this path returns ACCESS_RESTRICTED
        without ever falling back silently.
        """
        mode = (paper_mode or self.config.paper_data_mode).strip().upper()
        if mode in {"LIVE", "LIVE_ANALYSIS", "ZERODHA"}:
            decl = self.zerodha_adapter.declare_metadata(
                instrument=instrument,
                timestamp=None,
                freshness="RESTRICTED",
                error_status="LIVE / Zerodha data is prohibited from PaperBroker path.",
                status_override=DataStatus.ACCESS_RESTRICTED,
                paper_permitted_override=False,
            )
            return MarketBundle(
                instrument=instrument,
                data_source=self.zerodha_adapter.source_name,
                is_simulated=False,
                frames={},
                validation=DataValidationReport(
                    is_valid=False,
                    status=FeedStatus.ACCESS_RESTRICTED,
                    issues=["Paper trading path refused LIVE / Zerodha data source."],
                ),
                declaration=decl,
                warnings=["ACCESS RESTRICTED: Paper trading requires DEMO, HISTORICAL_CSV, or USER_CSV."],
            )
        return self.fetch_market_bundle(
            instrument=instrument,
            timeframes=timeframes,
            limit=limit,
            data_mode=mode,
            reference_time=reference_time,
        )

    def fetch_analysis_bundle(
        self,
        instrument: str,
        timeframes: Optional[List[str]] = None,
        limit: int = 300,
        analysis_mode: Optional[str] = None,
        reference_time: Optional[datetime] = None,
    ) -> MarketBundle:
        """Fetch dataset for Personal Market Analysis path (never auto-routed to PaperBroker)."""
        mode = (analysis_mode or self.config.analysis_data_mode).strip().upper()
        bundle = self.fetch_market_bundle(
            instrument=instrument,
            timeframes=timeframes,
            limit=limit,
            data_mode=mode,
            reference_time=reference_time,
        )
        # Ensure live analysis bundles explicitly cannot enter PaperBroker
        if mode in {"LIVE", "LIVE_ANALYSIS"}:
            from dataclasses import replace

            bundle.declaration = replace(bundle.declaration, paper_trading_permitted=False)
        return bundle

    def fetch_market_bundle(
        self,
        instrument: str,
        timeframes: Optional[List[str]] = None,
        limit: int = 300,
        data_mode: Optional[str] = None,
        reference_time: Optional[datetime] = None,
    ) -> MarketBundle:
        """Fetch 5m/15m/1h frames, metadata, and optional option chain / depth."""
        mode = (data_mode or self.config.data_mode).strip().upper()
        tfs = timeframes or self.config.strategy.timeframes
        primary_tf = self.config.strategy.primary_timeframe
        adapter = self._select_adapter(instrument, mode)
        is_live_mode = mode in {"LIVE", "LIVE_ANALYSIS"}

        frames: Dict[str, pd.DataFrame] = {}
        warnings: List[str] = []

        try:
            for tf in tfs:
                tf_limit = min(limit, 120) if tf == "1h" else limit
                raw_df = adapter.fetch_ohlcv(instrument=instrument, timeframe=tf, limit=tf_limit)
                frames[tf] = normalize_ohlcv_dataframe(raw_df)
        except PermissionError as exc:
            logger.warning("Access restricted for %s (%s): %s", instrument, mode, exc)
            decl = adapter.declare_metadata(
                instrument=instrument,
                timestamp=None,
                freshness="RESTRICTED",
                error_status=str(exc),
                status_override=DataStatus.ACCESS_RESTRICTED,
                paper_permitted_override=False,
            )
            return MarketBundle(
                instrument=instrument,
                data_source=adapter.source_name,
                is_simulated=adapter.is_simulated,
                frames={},
                validation=DataValidationReport(
                    is_valid=False,
                    status=FeedStatus.ACCESS_RESTRICTED,
                    issues=[str(exc)],
                ),
                declaration=decl,
                warnings=[str(exc)],
            )
        except Exception as exc:
            logger.error("Data fetch error for %s (%s): %s", instrument, mode, exc)
            decl = adapter.declare_metadata(
                instrument=instrument,
                timestamp=None,
                freshness="UNAVAILABLE",
                error_status=str(exc),
                status_override=DataStatus.DATA_UNAVAILABLE,
                paper_permitted_override=False,
            )
            return MarketBundle(
                instrument=instrument,
                data_source=adapter.source_name,
                is_simulated=adapter.is_simulated,
                frames={},
                validation=DataValidationReport(
                    is_valid=False,
                    status=FeedStatus.UNAVAILABLE,
                    issues=[f"Feed error ({adapter.source_name}): {exc}"],
                ),
                declaration=decl,
                warnings=[str(exc)],
            )

        primary_df = frames.get(primary_tf)
        if primary_df is None and frames:
            primary_tf = next(iter(frames.keys()))
            primary_df = frames[primary_tf]

        max_age = (
            self.config.risk.stale_data_max_age_seconds.get(instrument, 300)
            if is_live_mode
            else None
        )
        validation = validate_ohlcv(
            primary_df,
            timeframe=primary_tf,
            max_age_seconds=max_age,
            reference_time=reference_time,
            is_demo=(mode == "DEMO"),
            min_bars=55,
        )

        spot_price = (
            float(primary_df["close"].iloc[-1])
            if primary_df is not None and not primary_df.empty
            else None
        )

        if not validation.is_valid:
            disp_status = (
                DataStatus.DATA_UNAVAILABLE
                if validation.status in {FeedStatus.STALE, FeedStatus.UNAVAILABLE, FeedStatus.MISSING_DATA}
                else adapter.display_status
            )
            fresh_str = "STALE" if validation.status == FeedStatus.STALE else "UNAVAILABLE"
            err_str = "; ".join(validation.issues)
            paper_ok = False
        else:
            disp_status = DataStatus.LIVE_DATA if is_live_mode else adapter.display_status
            fresh_str = "FRESH" if is_live_mode else ("DEMO" if mode == "DEMO" else "HISTORICAL")
            err_str = None
            paper_ok = adapter.paper_trading_permitted and not is_live_mode

        decl = adapter.declare_metadata(
            instrument=instrument,
            timestamp=validation.latest_timestamp,
            freshness=fresh_str,
            error_status=err_str,
            status_override=disp_status,
            paper_permitted_override=paper_ok,
        )

        option_chain = []
        market_depth = None
        extra_metadata: Dict[str, object] = {}

        spec = self.config.instruments.get(instrument)
        if spec and spec.instrument_type == "INDEX_OPTIONS":
            if is_live_mode:
                try:
                    option_chain = adapter.fetch_option_chain(instrument, spot_price=spot_price)
                except Exception as exc:
                    warnings.append(f"Option chain unavailable from {adapter.source_name}: {exc}")
            elif mode == "DEMO":
                option_chain = self.demo_adapter.fetch_option_chain(instrument, spot_price=spot_price)
            else:
                # Historical/User CSV mode has spot candles only unless user imports option-chain data;
                # NEVER silently fabricate live or historical options data.
                warnings.append(
                    "Option-chain data unavailable for CSV spot dataset (not fabricated)."
                )

        if instrument == "BTCINR" and is_live_mode and isinstance(adapter, CoinDCXMarketData):
            try:
                market_depth = adapter.fetch_orderbook()
            except Exception as exc:
                warnings.append(f"CoinDCX orderbook snapshot unavailable: {exc}")

        if instrument == "CRUDEOIL":
            if isinstance(adapter, MCXMarketData):
                extra_metadata["mcx_contract"] = adapter.fetch_contract_metadata()
            else:
                extra_metadata["mcx_contract"] = self.mcx_adapter.fetch_contract_metadata()

        return MarketBundle(
            instrument=instrument,
            data_source=adapter.source_name,
            is_simulated=adapter.is_simulated,
            frames=frames,
            validation=validation,
            declaration=decl,
            option_chain=option_chain,
            spot_price=spot_price,
            market_depth=market_depth,
            extra_metadata=extra_metadata,
            warnings=warnings + validation.issues,
        )

    def feed_status_summary(self, data_mode: Optional[str] = None) -> Dict[str, Dict[str, str]]:
        mode = (data_mode or self.config.analysis_data_mode).strip().upper()
        summary: Dict[str, Dict[str, str]] = {}
        for inst in self.config.instruments:
            adapter = self._select_adapter(inst, mode)
            health = adapter.health_check()
            health["mode"] = mode
            summary[inst] = health
        return summary
