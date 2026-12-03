"""Disabled live-execution stub enforcing strict PAPER TRADING safety lock."""

from __future__ import annotations

from typing import Any, Dict

from marketpilot.execution.base import BaseExecutionAdapter


class LiveTradingDisabledError(PermissionError):
    """Raised whenever any component attempts live real-money order execution."""


class DisabledLiveExecutionAdapter(BaseExecutionAdapter):
    """Safety-locked stub for future broker execution interfaces.

    Any attempt to place a live order fails safely with LiveTradingDisabledError.
    Future live trading requires:
      1. Separate explicit development & security phase.
      2. Regulatory/SEBI/exchange algo compliance (static IP, algo ID, approvals).
      3. Extensive out-of-sample & live-data paper-trading validation.
      4. Explicit user sign-off.
    """

    def is_live_enabled(self) -> bool:
        return False

    def place_order(self, **kwargs: Any) -> Dict[str, Any]:
        raise LiveTradingDisabledError(
            "LIVE EXECUTION IS NOT ENABLED. MarketPilot AI is strictly restricted "
            "to PAPER TRADING MODE. Real-money broker order placement is permanently "
            "blocked until a separate compliance-reviewed phase and explicit approval."
        )
