"""Dedicated SENSEX analysis-only module (BSE / BFO)."""

from __future__ import annotations

from marketpilot.analysis.reports import AnalysisReport, BaseInstrumentAnalyzer
from marketpilot.data.base import MarketBundle
from marketpilot.models import InstrumentSpec


class SensexAnalyzer(BaseInstrumentAnalyzer):
    """Produces SENSEX technical observations strictly decoupled from PaperBroker."""

    def analyze(self, spec: InstrumentSpec, bundle: MarketBundle) -> AnalysisReport:
        limitations = [
            f"BSE trading hours: {spec.trading_hours.open_time}-{spec.trading_hours.close_time} IST Mon-Fri.",
            f"Configured BFO SENSEX lot size: {int(spec.lot_size)} units (20 for 2026 series; 25 from Jan 2027 expiry series).",
            "BSE index spot volume may be zero on live feeds; check BFO derivatives quotes separately.",
        ]
        return self.build_report(spec, bundle, extra_limitations=limitations)
