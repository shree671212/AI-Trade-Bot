"""Read-only CoinDCX REST market-data adapter (https://docs.coindcx.com/).

Implements ONLY verified official CoinDCX endpoints:
  - Public: GET https://api.coindcx.com/exchange/ticker
  - Public: GET https://public.coindcx.com/market_data/candles
  - Public: GET https://api.coindcx.com/market_data/orderbook
  - Public: GET https://api.coindcx.com/exchange/v1/market_details
  - Optional read-only authenticated: POST https://api.coindcx.com/exchange/v1/users/balances

No order placement or withdrawal endpoints are implemented.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

from marketpilot.data.base import BaseMarketDataAdapter
from marketpilot.models import DataStatus
from marketpilot.utils.time_utils import IST

logger = logging.getLogger("marketpilot.brokers.coindcx")


class CoinDCXMarketData(BaseMarketDataAdapter):
    """Official CoinDCX public market-data & optional read-only balance adapter."""

    source_name = "CoinDCXMarketData"
    data_type = "LIVE_CRYPTO_SPOT"
    historical_or_live = "LIVE"
    permissions_or_restrictions = (
        "COINDCX_READ_ONLY: Public ticker, candles, orderbook, & optional read-only balances. "
        "Withdrawals & live execution disabled; kept separate from Zerodha & PaperBroker."
    )
    update_frequency = "Public REST candles (1m..1d) & orderbook snapshot"
    display_status = DataStatus.LIVE_DATA
    paper_trading_permitted = False  # Live feed reserved for Analysis Path unless exported as historical CSV
    is_simulated = False

    API_BASE = "https://api.coindcx.com"
    PUBLIC_BASE = "https://public.coindcx.com"

    _INTERVAL_MAP = {
        "1m": "1m",
        "5m": "5m",
        "15m": "15m",
        "30m": "30m",
        "1h": "1h",
        "4h": "4h",
        "1d": "1d",
    }

    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        default_market: str = "BTCINR",
        default_pair: str = "I-BTC_INR",
        session: Optional[requests.Session] = None,
        timeout_seconds: int = 12,
        max_retries: int = 3,
    ) -> None:
        self.api_key = api_key.strip()
        self.api_secret = api_secret.strip()
        self.default_market = default_market
        self.default_pair = default_pair
        self.session = session or requests.Session()
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    def _get_with_retry(self, url: str, params: Optional[Dict[str, Any]] = None) -> Any:
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout_seconds)
                if resp.status_code == 429 or resp.status_code >= 500:
                    backoff = min(8.0, 0.7 * (2**attempt))
                    logger.warning(
                        "CoinDCX HTTP %s on %s; retrying in %.1fs",
                        resp.status_code,
                        url,
                        backoff,
                    )
                    time.sleep(backoff)
                    continue
                resp.raise_for_status()
                return resp.json()
            except requests.RequestException as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(min(6.0, 0.6 * (2**attempt)))
                    continue
                raise RuntimeError(f"CoinDCX request failed for {url}: {exc}") from exc
        raise RuntimeError(f"CoinDCX request failed after retries: {last_exc}")

    def fetch_market_details(self, market: Optional[str] = None) -> Dict[str, Any]:
        """Verify official CoinDCX symbol/precision metadata via /exchange/v1/market_details."""
        target = market or self.default_market
        details = self._get_with_retry(f"{self.API_BASE}/exchange/v1/market_details")
        for item in details:
            if item.get("coindcx_name") == target or item.get("symbol") == target:
                return item
        raise LookupError(f"Market '{target}' not found in CoinDCX market_details.")

    def fetch_ticker(self, market: Optional[str] = None) -> Dict[str, Any]:
        """Fetch latest CoinDCX ticker snapshot for BTCINR."""
        target = market or self.default_market
        tickers = self._get_with_retry(f"{self.API_BASE}/exchange/ticker")
        for item in tickers:
            if item.get("market") == target:
                return item
        raise LookupError(f"Market '{target}' not found in CoinDCX ticker response.")

    def fetch_orderbook(self, pair: Optional[str] = None, depth: int = 20) -> Dict[str, Any]:
        """Fetch public market depth snapshot via GET /market_data/orderbook."""
        valid_depths = [1, 5, 10, 20, 50, 100, 200]
        chosen_depth = min(valid_depths, key=lambda d: abs(d - depth))
        raw = self._get_with_retry(
            f"{self.API_BASE}/market_data/orderbook",
            params={"pair": pair or self.default_pair, "depth": chosen_depth},
        )
        bids = raw.get("bids", {})
        asks = raw.get("asks", {})
        best_bid = max((float(p) for p in bids.keys()), default=None)
        best_ask = min((float(p) for p in asks.keys()), default=None)
        spread_pct = (
            round((best_ask - best_bid) / ((best_ask + best_bid) / 2.0) * 100.0, 4)
            if best_bid and best_ask and best_bid > 0
            else None
        )
        return {
            "pair": pair or self.default_pair,
            "timestamp": raw.get("timestamp"),
            "best_bid": best_bid,
            "best_ask": best_ask,
            "spread_pct": spread_pct,
            "bid_levels": len(bids),
            "ask_levels": len(asks),
            "total_bid_qty": round(sum(float(q) for q in bids.values()), 6),
            "total_ask_qty": round(sum(float(q) for q in asks.values()), 6),
        }

    def fetch_ohlcv(
        self, instrument: str = "BTCINR", timeframe: str = "15m", limit: int = 300
    ) -> pd.DataFrame:
        """Fetch OHLCV candles from https://public.coindcx.com/market_data/candles."""
        if instrument != "BTCINR":
            raise ValueError(f"CoinDCXMarketData handles BTCINR only, got {instrument}")
        interval = self._INTERVAL_MAP.get(timeframe)
        if not interval:
            raise ValueError(f"Unsupported CoinDCX interval '{timeframe}'")

        capped_limit = min(max(int(limit), 1), 1000)
        raw = self._get_with_retry(
            f"{self.PUBLIC_BASE}/market_data/candles",
            params={"pair": self.default_pair, "interval": interval, "limit": capped_limit},
        )
        if not isinstance(raw, list) or not raw:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

        rows = []
        for item in raw:
            ts_ms = int(item["time"])
            ts = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).astimezone(IST)
            rows.append(
                {
                    "timestamp": ts,
                    "open": float(item["open"]),
                    "high": float(item["high"]),
                    "low": float(item["low"]),
                    "close": float(item["close"]),
                    "volume": float(item["volume"]),
                }
            )
        df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
        return df.tail(limit).reset_index(drop=True)

    def fetch_readonly_balances(self) -> List[Dict[str, Any]]:
        """Optional read-only balance inquiry using HMAC-SHA256 authentication (no withdrawal/orders)."""
        if not (self.api_key and self.api_secret):
            raise PermissionError(
                "CoinDCX API credentials not configured (COINDCX_API_KEY / COINDCX_API_SECRET)."
            )
        body = {"timestamp": int(time.time() * 1000)}
        json_body = json.dumps(body, separators=(",", ":"))
        signature = hmac.new(
            self.api_secret.encode("utf-8"),
            json_body.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        headers = {
            "Content-Type": "application/json",
            "X-AUTH-APIKEY": self.api_key,
            "X-AUTH-SIGNATURE": signature,
        }
        resp = self.session.post(
            f"{self.API_BASE}/exchange/v1/users/balances",
            data=json_body,
            headers=headers,
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        return resp.json()

    def health_check(self) -> Dict[str, str]:
        return {
            "adapter": self.source_name,
            "status": "PUBLIC_READY" if not self.api_key else "AUTHENTICATED_READ_ONLY",
            "display_status": self.display_status.value,
            "paper_trading_permitted": str(self.paper_trading_permitted),
            "withdrawal_permissions": "DISABLED",
        }


# Backward-compatible alias
CoinDCXAdapter = CoinDCXMarketData
