"""Telegram alert notifier with data-source labelling, secret protection, & retries."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

import requests

from marketpilot.analysis.reports import AnalysisReport
from marketpilot.config import TelegramConfig
from marketpilot.models import PaperPosition, PaperTrade, TradeSignal
from marketpilot.utils.logging_utils import redact_text

logger = logging.getLogger("marketpilot.alerts.telegram")


class TelegramNotifier:
    """Sends formatted MarketPilot AI notifications via Telegram Bot API."""

    API_BASE = "https://api.telegram.org"

    def __init__(
        self,
        config: TelegramConfig,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.config = config
        self.session = session or requests.Session()
        self._last_alert_keys: Dict[str, float] = {}

    @property
    def is_configured(self) -> bool:
        return bool(self.config.bot_token and self.config.chat_id)

    def send_message(
        self,
        text: str,
        force: bool = False,
        dedup_key: Optional[str] = None,
        dedup_seconds: int = 120,
    ) -> Dict[str, Any]:
        """Send a safe message without ever logging tokens, with optional dedup protection."""
        if dedup_key:
            now_m = time.monotonic()
            last_m = self._last_alert_keys.get(dedup_key)
            if last_m is not None and (now_m - last_m) < dedup_seconds:
                return {"sent": False, "status": "DEDUP_SUPPRESSED", "detail": dedup_key}
            self._last_alert_keys[dedup_key] = now_m

        if not self.config.enabled and not force:
            return {"sent": False, "status": "DISABLED", "detail": "Telegram alerts disabled."}
        if not self.is_configured:
            return {
                "sent": False,
                "status": "UNCONFIGURED",
                "detail": "TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing in .env.",
            }

        url = f"{self.API_BASE}/bot{self.config.bot_token}/sendMessage"
        payload = {
            "chat_id": self.config.chat_id,
            "text": text[:4096],
            "disable_web_page_preview": True,
        }

        last_err = ""
        for attempt in range(self.config.max_retries + 1):
            try:
                resp = self.session.post(
                    url, json=payload, timeout=self.config.timeout_seconds
                )
                if resp.status_code == 429 or resp.status_code >= 500:
                    time.sleep(min(5.0, 0.8 * (2**attempt)))
                    continue
                if resp.status_code >= 400:
                    safe_body = redact_text(resp.text[:250])
                    logger.error("Telegram API HTTP %s: %s", resp.status_code, safe_body)
                    return {"sent": False, "status": f"HTTP_{resp.status_code}", "detail": safe_body}
                return {"sent": True, "status": "SENT"}
            except requests.RequestException as exc:
                last_err = redact_text(str(exc))
                if attempt < self.config.max_retries:
                    time.sleep(min(4.0, 0.5 * (2**attempt)))
                    continue
        logger.error("Telegram send failed after retries: %s", last_err)
        return {"sent": False, "status": "ERROR", "detail": last_err}

    def test_notification(self) -> Dict[str, Any]:
        msg = (
            "MARKETPILOT AI\n"
            "Mode: PAPER / ANALYSIS TEST\n"
            "Source: SYSTEM DIAGNOSTIC\n"
            "Telegram alert channel is connected and operational.\n"
            "No live orders placed."
        )
        return self.send_message(msg, force=True)

    @staticmethod
    def format_analysis_message(report: AnalysisReport) -> str:
        rsi = report.indicator_readings.get("rsi_14", "N/A")
        macd = report.indicator_readings.get("macd", "N/A")
        return "\n".join(
            [
                "MARKETPILOT AI",
                f"Instrument: {report.display_name}",
                f"Source: {report.display_status.value} ({report.data_source})",
                f"Trend: {report.market_trend.value}",
                f"Momentum: {report.momentum}",
                f"RSI: {rsi}",
                f"MACD: {macd}",
                "Mode: ANALYSIS ONLY",
                "No live orders placed.",
            ]
        )

    @staticmethod
    def format_signal_message(signal: TradeSignal) -> str:
        mode_str = "PAPER TRADING" if signal.paper_trading_permitted else "ANALYSIS ONLY"
        lines = [
            "MARKETPILOT AI",
            f"Instrument: {signal.instrument} -> {signal.direction.value}",
            f"Source: {signal.data_status.value} ({signal.data_source})",
            f"Timeframe: {signal.timeframe} | Trend: {signal.market_trend.value}",
            f"Confidence Score (non-probabilistic): {signal.confidence_score:.1f}/100",
        ]
        if signal.entry_low is not None and signal.entry_high is not None:
            lines.append(f"Reference Zone: {signal.entry_low:,.2f} - {signal.entry_high:,.2f}")
        if signal.stop_loss is not None and signal.target_1 is not None and signal.target_2 is not None:
            lines.append(
                f"SL: {signal.stop_loss:,.2f} | T1: {signal.target_1:,.2f} | T2: {signal.target_2:,.2f} (1:{signal.risk_reward_ratio:.2f})"
            )
        if signal.option_idea and signal.option_idea.contract.ltp is not None:
            c = signal.option_idea.contract
            lines.append(
                f"Option Research: {c.tradingsymbol} LTP ₹{c.ltp:.2f} | "
                f"SL ₹{signal.option_idea.stop_loss_premium:.2f} | "
                f"T1 ₹{signal.option_idea.target_1_premium:.2f}"
            )
        lines.append("Reasons: " + "; ".join(signal.strategy_reasons[:3]))
        lines.append("Invalidation: " + "; ".join(signal.invalidation_conditions[:2]))
        lines.append(f"Mode: {mode_str}")
        lines.append("No live orders placed.")
        return "\n".join(lines)

    def notify_analysis_completed(self, report: AnalysisReport) -> Dict[str, Any]:
        return self.send_message(
            self.format_analysis_message(report),
            dedup_key=f"analysis:{report.instrument}:{report.latest_timestamp}",
        )

    def notify_signal(self, signal: TradeSignal) -> Dict[str, Any]:
        if not signal.is_actionable:
            return {"sent": False, "status": "SKIPPED_NO_TRADE"}
        return self.send_message(
            self.format_signal_message(signal),
            dedup_key=f"signal:{signal.instrument}:{signal.direction.value}:{signal.signal_timestamp.isoformat()}",
        )

    def notify_entry_update(self, pos: PaperPosition, event: str = "SIMULATED PAPER ENTRY") -> Dict[str, Any]:
        msg = (
            "MARKETPILOT AI\n"
            f"Event: {event}\n"
            f"Symbol: {pos.trade_symbol} ({pos.direction})\n"
            f"Source: {pos.data_source}\n"
            f"Qty: {pos.quantity:g} | Entry: {pos.entry_price:,.2f}\n"
            f"SL: {pos.stop_loss:,.2f} | T1: {pos.target_1:,.2f} | T2: {pos.target_2:,.2f}\n"
            f"Max Risk: ₹{pos.risk_amount_inr:,.2f}\n"
            "Mode: PAPER / SIMULATED ONLY\n"
            "No live orders placed."
        )
        return self.send_message(msg)

    def notify_trade_exit(self, trade: PaperTrade) -> Dict[str, Any]:
        msg = (
            "MARKETPILOT AI\n"
            f"Event: SIMULATED TRADE EXIT ({trade.exit_reason})\n"
            f"Symbol: {trade.trade_symbol} ({trade.direction})\n"
            f"Source: {trade.data_source}\n"
            f"Entry: {trade.entry_price:,.2f} -> Exit: {trade.exit_price:,.2f}\n"
            f"Net P&L: ₹{trade.net_pnl_inr:,.2f} ({trade.r_multiple:+.2f}R) | Costs: ₹{trade.total_costs_inr:,.2f}\n"
            "Mode: PAPER / SIMULATED ONLY\n"
            "No live orders placed."
        )
        return self.send_message(msg)

    def notify_daily_pnl(self, portfolio: Dict[str, Any], daily_pnl_inr: float) -> Dict[str, Any]:
        msg = (
            "MARKETPILOT AI\n"
            "Event: DAILY SIMULATED P&L REPORT\n"
            "Source: PAPER PORTFOLIO LEDGER\n"
            f"Equity: ₹{portfolio['equity_inr']:,.2f}\n"
            f"Daily Realized P&L: ₹{daily_pnl_inr:,.2f}\n"
            f"Unrealized P&L: ₹{portfolio['unrealized_pnl_inr']:,.2f}\n"
            f"Open Positions: {portfolio['open_positions_count']}\n"
            "Mode: PAPER / SIMULATED ONLY\n"
            "No live orders placed."
        )
        return self.send_message(msg)

    def notify_data_error(self, instrument: str, source: str, status: str, detail: str) -> Dict[str, Any]:
        msg = (
            "MARKETPILOT AI\n"
            "Event: DATA FEED WARNING\n"
            f"Instrument: {instrument}\n"
            f"Source: {source} ({status})\n"
            f"Detail: {redact_text(detail)}\n"
            "Action: Signals halted cleanly.\n"
            "No live orders placed."
        )
        return self.send_message(msg, dedup_key=f"data_err:{instrument}:{status}")

    def notify_restricted_source(self, instrument: str, source: str, detail: str) -> Dict[str, Any]:
        msg = (
            "MARKETPILOT AI\n"
            "Event: RESTRICTED DATA-SOURCE BLOCKED\n"
            f"Instrument: {instrument}\n"
            f"Source: {source}\n"
            f"Detail: {redact_text(detail)}\n"
            "Mode: COMPLIANCE PROTECTION\n"
            "No live orders placed."
        )
        return self.send_message(msg, dedup_key=f"restricted:{instrument}:{source}")

    def notify_risk_breach(self, message: str) -> Dict[str, Any]:
        return self.send_message(
            f"MARKETPILOT AI\nEvent: RISK LIMIT BREACH\nDetail: {redact_text(message)}\nMode: PAPER / SIMULATED ONLY\nNo live orders placed."
        )

    def notify_error(self, error_message: str) -> Dict[str, Any]:
        return self.send_message(
            f"MARKETPILOT AI\nEvent: APPLICATION ERROR\nDetail: {redact_text(error_message)}\nNo live orders placed."
        )
