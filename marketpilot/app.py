"""Main MarketPilot AI application orchestrator and CLI entrypoint.

Enforces architectural separation between:
  Path A: Personal Market Analysis Path (run_personal_analysis_cycle) — NEVER calls PaperBroker.open()
  Path B: Historical / Demo Paper Trading Path (run_paper_trading_cycle) — authorized datasets only
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
from dataclasses import asdict
from typing import Any, Dict, List, Optional

from marketpilot.ai_models.regime_ml import MarketMLSuite
from marketpilot.alerts.telegram import TelegramNotifier
from marketpilot.analysis.nifty import Nifty50Analyzer
from marketpilot.analysis.options_research import IndianOptionsResearcher, OptionsResearchReport
from marketpilot.analysis.reports import AnalysisReport, BaseInstrumentAnalyzer
from marketpilot.analysis.sensex import SensexAnalyzer
from marketpilot.backtesting.engine import BacktestEngine
from marketpilot.config import AppConfig, load_config
from marketpilot.data.adapters import validate_paper_source_for_bundle
from marketpilot.data.base import MarketBundle
from marketpilot.data.demo_data import export_demo_samples
from marketpilot.data.market_service import MarketDataService
from marketpilot.database import DatabaseManager
from marketpilot.execution.disabled_live import DisabledLiveExecutionAdapter
from marketpilot.models import DataStatus, PaperTrade, RiskCheckResult, TradeSignal
from marketpilot.paper_trading.engine import PaperBroker
from marketpilot.reporting.metrics import compute_performance_summary
from marketpilot.strategies.engine import StrategyOrchestrator
from marketpilot.utils.logging_utils import setup_logging
from marketpilot.utils.time_utils import now_ist

logger = logging.getLogger("marketpilot.app")


class MarketPilotApp:
    """Coordinates isolated Personal Analysis and Demo/Historical Paper Trading paths."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or load_config()
        setup_logging(
            log_dir=self.config.resolve_path(self.config.log_dir),
            level=self.config.log_level,
        )
        self.db = DatabaseManager(
            db_path=self.config.resolve_path(self.config.db_path),
            initial_capital_inr=self.config.initial_capital_inr,
        )
        self.market_service = MarketDataService(self.config)
        self.ml_suite = MarketMLSuite(self.config.ml, self.config.strategy)
        self.strategy = StrategyOrchestrator(self.config, db=self.db, ml_suite=self.ml_suite)
        self.paper_broker = PaperBroker(self.config, db=self.db)
        self.paper_engine = self.paper_broker  # Backward-compatible attribute alias
        self.backtester = BacktestEngine(self.config)
        self.telegram = TelegramNotifier(self.config.telegram)
        self.live_execution_guard = DisabledLiveExecutionAdapter()

        # Analysis-Only sub-analyzers (never wired to PaperBroker)
        self.nifty_analyzer = Nifty50Analyzer(self.config.strategy)
        self.sensex_analyzer = SensexAnalyzer(self.config.strategy)
        self.generic_analyzer = BaseInstrumentAnalyzer(self.config.strategy)
        self.options_researcher = IndianOptionsResearcher()

        self._shutdown_requested = False

    def request_shutdown(self) -> None:
        self._shutdown_requested = True
        logger.info("Graceful shutdown requested.")

    def health_check(self) -> Dict[str, Any]:
        portfolio = self.db.get_portfolio_state()
        return {
            "app": self.config.app_name,
            "version": self.config.version,
            "trading_mode": self.config.trading_mode,
            "live_execution_enabled": self.live_execution_guard.is_live_enabled(),
            "analysis_data_mode": self.config.analysis_data_mode,
            "paper_data_mode": self.config.paper_data_mode,
            "zerodha_personal_analysis_only": self.config.credentials.zerodha_personal_analysis_only,
            "database_ok": True,
            "equity_inr": portfolio["equity_inr"],
            "emergency_stop": self.paper_broker.is_emergency_stop_active(),
            "daily_kill_switch": self.paper_broker.is_daily_kill_switch_active(),
            "analysis_feeds": self.market_service.feed_status_summary(self.config.analysis_data_mode),
            "paper_feeds": self.market_service.feed_status_summary(self.config.paper_data_mode),
            "telegram_configured": self.telegram.is_configured,
            "telegram_enabled": self.config.telegram.enabled,
            "timestamp_ist": now_ist().isoformat(),
        }

    # ------------------------------------------------------------------
    # PATH A: Personal Market Analysis Path (STRICTLY NO PaperBroker)
    # ------------------------------------------------------------------
    def run_personal_analysis_cycle(
        self,
        analysis_mode: Optional[str] = None,
        enforce_market_hours: bool = False,
        notify: bool = False,
    ) -> Dict[str, Any]:
        """Analyze markets for personal research ONLY.

        ARCHITECTURAL INVARIANT: This method NEVER invokes `self.paper_broker.open()`.
        """
        mode = (analysis_mode or self.config.analysis_data_mode).strip().upper()
        bundles: Dict[str, MarketBundle] = {}
        reports: Dict[str, AnalysisReport] = {}
        options_reports: Dict[str, OptionsResearchReport] = {}
        signals: Dict[str, TradeSignal] = {}

        for inst, spec in self.config.instruments.items():
            if self._shutdown_requested:
                break
            bundle = self.market_service.fetch_analysis_bundle(inst, analysis_mode=mode)
            bundles[inst] = bundle

            if inst == "NIFTY50":
                rep = self.nifty_analyzer.analyze(spec, bundle)
            elif inst == "SENSEX":
                rep = self.sensex_analyzer.analyze(spec, bundle)
            else:
                rep = self.generic_analyzer.build_report(spec, bundle)
            reports[inst] = rep

            if spec.instrument_type == "INDEX_OPTIONS":
                options_reports[inst] = self.options_researcher.analyze_chain(
                    instrument=inst,
                    contracts=bundle.option_chain,
                    spot_price=bundle.spot_price,
                    data_source=bundle.data_source,
                    data_status=bundle.display_status,
                )

            sig = self.strategy.generate_signal(
                bundle,
                enforce_market_hours=enforce_market_hours,
                persist_signal=False,
            )
            signals[inst] = sig

            if notify:
                if bundle.display_status == DataStatus.ACCESS_RESTRICTED:
                    self.telegram.notify_restricted_source(
                        inst, bundle.data_source, "; ".join(bundle.warnings)
                    )
                elif bundle.display_status == DataStatus.DATA_UNAVAILABLE:
                    self.telegram.notify_data_error(
                        inst,
                        bundle.data_source,
                        bundle.validation.status.value,
                        "; ".join(bundle.warnings),
                    )
                else:
                    self.telegram.notify_analysis_completed(rep)

        return {
            "path": "PERSONAL_ANALYSIS_ONLY",
            "analysis_mode": mode,
            "bundles": bundles,
            "reports": reports,
            "options_reports": options_reports,
            "signals": signals,
        }

    # ------------------------------------------------------------------
    # PATH B: Historical / Demo Paper Trading Path
    # ------------------------------------------------------------------
    def run_paper_trading_cycle(
        self,
        paper_mode: Optional[str] = None,
        execute_paper: bool = True,
        enforce_market_hours: bool = False,
        notify: bool = True,
    ) -> Dict[str, Any]:
        """Run strategy + simulated execution strictly on authorized DEMO/HISTORICAL datasets."""
        mode = (paper_mode or self.config.paper_data_mode).strip().upper()
        bundles: Dict[str, MarketBundle] = {}
        signals: Dict[str, TradeSignal] = {}
        risk_results: Dict[str, RiskCheckResult] = {}
        opened_positions = []
        closed_trades: List[PaperTrade] = []

        price_map: Dict[str, float] = {}
        ohlc_map: Dict[str, tuple[float, float]] = {}
        primary_tf = self.config.strategy.primary_timeframe

        for inst in self.config.instruments:
            if self._shutdown_requested:
                break
            bundle = self.market_service.fetch_paper_bundle(inst, paper_mode=mode)
            bundles[inst] = bundle

            ok_for_paper, _ = validate_paper_source_for_bundle(bundle)
            df_p = bundle.frames.get(primary_tf)
            if ok_for_paper and bundle.validation.is_valid and df_p is not None and not df_p.empty:
                last_row = df_p.iloc[-1]
                price_map[inst] = float(last_row["close"])
                ohlc_map[inst] = (float(last_row["low"]), float(last_row["high"]))
                for opt in bundle.option_chain:
                    if opt.ltp is not None and opt.is_simulated:
                        price_map[opt.tradingsymbol] = float(opt.ltp)

        if price_map:
            closed_trades = self.paper_broker.mark_to_market(price_map, ohlc_map)
            if notify:
                for tr in closed_trades:
                    self.telegram.notify_trade_exit(tr)

        for inst, bundle in bundles.items():
            sig = self.strategy.generate_signal(
                bundle,
                enforce_market_hours=enforce_market_hours,
                persist_signal=True,
            )
            signals[inst] = sig

            if bundle.display_status == DataStatus.ACCESS_RESTRICTED:
                self.db.log_risk_event(
                    "SOURCE_RESTRICTED_REJECTED",
                    "; ".join(bundle.warnings),
                    instrument=inst,
                )
                if notify:
                    self.telegram.notify_restricted_source(
                        inst, bundle.data_source, "; ".join(bundle.warnings)
                    )
                continue

            if sig.is_actionable:
                if notify:
                    self.telegram.notify_signal(sig)
                if execute_paper:
                    pos, risk_res = self.paper_broker.open(sig)
                    risk_results[inst] = risk_res
                    if pos is not None:
                        opened_positions.append(pos)
                        if notify:
                            self.telegram.notify_entry_update(pos)
                    elif notify:
                        self.telegram.notify_risk_breach(
                            f"{inst}: {'; '.join(risk_res.reasons)}"
                        )

        return {
            "path": "PAPER_TRADING_SIMULATION",
            "paper_mode": mode,
            "bundles": bundles,
            "signals": signals,
            "risk_results": risk_results,
            "opened_positions": opened_positions,
            "closed_trades": closed_trades,
            "portfolio": self.db.get_portfolio_state(),
        }

    def run_scan_cycle(
        self,
        execute_paper: bool = True,
        enforce_market_hours: bool = False,
        data_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Unified helper routing LIVE modes strictly to Analysis-Only and DEMO/CSV to Paper."""
        mode = (data_mode or self.config.data_mode).strip().upper()
        if mode in {"LIVE", "LIVE_ANALYSIS"}:
            if execute_paper:
                logger.warning(
                    "Requested execute_paper=True with LIVE data mode; blocked by Zerodha/live "
                    "compliance separation. Running Personal Analysis Only."
                )
            analysis_out = self.run_personal_analysis_cycle(
                analysis_mode=mode,
                enforce_market_hours=enforce_market_hours,
                notify=True,
            )
            analysis_out["risk_results"] = {}
            analysis_out["opened_positions"] = []
            analysis_out["closed_trades"] = []
            analysis_out["portfolio"] = self.db.get_portfolio_state()
            return analysis_out

        return self.run_paper_trading_cycle(
            paper_mode=mode,
            execute_paper=execute_paper,
            enforce_market_hours=enforce_market_hours,
            notify=True,
        )


def _install_signal_handlers(app: MarketPilotApp) -> None:
    def _handler(signum: int, _frame: Any) -> None:
        logger.info("Received signal %s; initiating graceful shutdown.", signum)
        app.request_shutdown()

    for sig_name in ("SIGINT", "SIGTERM"):
        if hasattr(signal, sig_name):
            signal.signal(getattr(signal, sig_name), _handler)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="MarketPilot AI CLI (PAPER & ANALYSIS ONLY)")
    sub = parser.add_subparsers(dest="command", required=True)

    scan_p = sub.add_parser("scan", help="Run paper-trading or analysis-only cycle")
    scan_p.add_argument(
        "--mode",
        choices=["DEMO", "CSV", "HISTORICAL_CSV", "USER_CSV", "LIVE", "LIVE_ANALYSIS"],
        default=None,
    )
    scan_p.add_argument("--no-paper-exec", action="store_true")
    scan_p.add_argument("--enforce-hours", action="store_true")

    ana_p = sub.add_parser("analyze", help="Run Personal Analysis-Only path (never calls PaperBroker)")
    ana_p.add_argument(
        "--mode",
        choices=["DEMO", "HISTORICAL_CSV", "USER_CSV", "LIVE_ANALYSIS"],
        default="DEMO",
    )
    ana_p.add_argument("--notify", action="store_true")

    sub.add_parser("health", help="Show application & feed health check")
    sub.add_parser("test-telegram", help="Send a test Telegram notification")

    bt_p = sub.add_parser("backtest", help="Run historical backtest on sample/CSV data")
    bt_p.add_argument("--instrument", default="BTCINR")
    bt_p.add_argument("--mode", choices=["DEMO", "HISTORICAL_CSV", "USER_CSV"], default="DEMO")

    sub.add_parser("export-samples", help="Generate deterministic sample CSV files")

    reset_p = sub.add_parser("reset-paper", help="Reset paper trading SQLite portfolio")
    reset_p.add_argument("--capital", type=float, default=None)

    sub.add_parser("emergency-stop", help="Activate global emergency stop")
    sub.add_parser("clear-emergency-stop", help="Clear global emergency stop")

    args = parser.parse_args(argv)
    app = MarketPilotApp()
    _install_signal_handlers(app)

    if args.command == "health":
        print(json.dumps(app.health_check(), indent=2, default=str))
        return 0

    if args.command == "test-telegram":
        res = app.telegram.test_notification()
        print(json.dumps(res, indent=2))
        return 0 if res.get("sent") else 1

    if args.command == "export-samples":
        paths = export_demo_samples(app.config.historical_csv_dir)
        print("Exported sample CSVs:")
        for k, p in paths.items():
            print(f"  {k}: {p}")
        return 0

    if args.command == "reset-paper":
        app.db.reset_paper_portfolio(args.capital)
        print("Paper portfolio reset.")
        return 0

    if args.command == "emergency-stop":
        app.paper_broker.activate_emergency_stop("CLI emergency stop invoked")
        print("EMERGENCY STOP ACTIVATED.")
        return 0

    if args.command == "clear-emergency-stop":
        app.paper_broker.clear_emergency_stop()
        print("Emergency stop cleared.")
        return 0

    if args.command == "backtest":
        bundle = app.market_service.fetch_paper_bundle(
            args.instrument, paper_mode=args.mode, limit=400
        )
        if not bundle.validation.is_valid:
            print(f"Backtest aborted: {bundle.display_status.value} — {bundle.warnings}")
            return 1
        df = bundle.frames[app.config.strategy.primary_timeframe]
        res = app.backtester.run(args.instrument, df)
        print(
            json.dumps(
                {
                    "instrument": res.instrument,
                    "data_source": bundle.data_source,
                    "initial_capital_inr": res.initial_capital_inr,
                    "final_equity_inr": res.final_equity_inr,
                    "summary": asdict(res.summary),
                    "rejected_signals_count": res.rejected_signals_count,
                    "warnings": res.warnings,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "analyze":
        out = app.run_personal_analysis_cycle(analysis_mode=args.mode, notify=args.notify)
        print(f"=== MarketPilot AI Personal Analysis ({out['analysis_mode']}) — NO PAPER BROKER ===")
        for inst, rep in out["reports"].items():
            print(
                f"- {rep.display_name} [{rep.display_status.value} | {rep.data_source}]: "
                f"Trend={rep.market_trend.value} | Mom={rep.momentum} | Vol={rep.volatility}"
            )
        return 0

    if args.command == "scan":
        result = app.run_scan_cycle(
            execute_paper=not args.no_paper_exec,
            enforce_market_hours=args.enforce_hours,
            data_mode=args.mode,
        )
        print(f"=== MarketPilot AI Scan ({result['path']}) ===")
        for inst, sig in result["signals"].items():
            print(
                f"- {inst}: {sig.direction.value} | Status={sig.data_status.value} | "
                f"Source={sig.data_source} | Trend={sig.market_trend.value} | Conf={sig.confidence_score:.1f}"
            )
            if sig.option_idea and sig.option_idea.contract.ltp is not None:
                c = sig.option_idea.contract
                print(
                    f"    Option Research: {c.tradingsymbol} LTP ₹{c.ltp:.2f} "
                    f"(SL ₹{sig.option_idea.stop_loss_premium:.2f}, T1 ₹{sig.option_idea.target_1_premium:.2f})"
                )
            if inst in result.get("risk_results", {}):
                rr = result["risk_results"][inst]
                print(f"    Risk Check: approved={rr.approved} -> {'; '.join(rr.reasons)}")
        p = result["portfolio"]
        print(
            f"Paper Equity: ₹{p['equity_inr']:,.2f} | Cash: ₹{p['cash_balance_inr']:,.2f} | "
            f"Open Positions: {p['open_positions_count']}"
        )
        trades = app.db.get_trades()
        perf = compute_performance_summary(trades, p["initial_capital_inr"])
        print(f"Closed Paper Trades: {perf.total_trades} | Net P&L: ₹{perf.net_pnl_inr:,.2f}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
