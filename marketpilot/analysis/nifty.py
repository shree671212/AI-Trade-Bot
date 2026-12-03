"""Dedicated NIFTY 50 analysis-only module (NSE / NFO)."""

from __future__ import annotations

from marketpilot.analysis.reports import AnalysisReport, BaseInstrumentAnalyzer
from marketpilot.data.base import MarketBundle
from marketpilot.models import InstrumentSpec


class Nifty50Analyzer(BaseInstrumentAnalyzer):
    """Produces NIFTY 50 technical observations strictly decoupled from PaperBroker."""

    def analyze(self, spec: InstrumentSpec, bundle: MarketBundle) -> AnalysisReport:
        limitations = [
            f"NSE trading hours: {spec.trading_hours.open_time}-{spec.trading_hours.close_time} IST Mon-Fri.",
            f"Current configured NFO NIFTY lot size: {int(spec.lot_size)} units.",
            "Index spot volume from exchange indices may be 0 or synthetic; interpret VWAP/volume carefully.",
        ]
        return self.build_report(spec, bundle, extra_limitations=limitations)
