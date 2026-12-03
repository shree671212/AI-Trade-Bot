"""Personal-Analysis-Only Zerodha Kite Connect v3 adapter.

COMPLIANCE & TERMS SAFEGUARDS:
- Zerodha Kite Connect API Terms prohibit using live Kite market data in virtual/mock
  or third-party paper-trading apps or redistributing live exchange feeds.
- Therefore, ZerodhaAnalysisAdapter strictly declares `paper_trading_permitted = False`
  and `display_status = ACCESS_RESTRICTED` (unless valid credentials AND explicit
  `personal_analysis_only=True` are configured for personal read-only observation).
- Implements ONLY documented Kite Connect v3 read endpoints:
    * GET /instruments/{exchange}
    * GET /instruments/historical/{instrument_token}/{interval}
    * GET /quote
    * GET /quote/ltp
- Never fabricates option-chain Greeks/IV when Kite quotes omit them.
- Never implements order placement or bypasses static-IP/SEBI/auth rules.
"""

from __future__ import annotations

import csv
import io
import logging
import threading
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

from marketpilot.data.base import BaseMarketDataAdapter
from marketpilot.models import DataStatus, InstrumentSpec, OptionContract
from marketpilot.utils.time_utils import ensure_ist, now_ist

logger = logging.getLogger("marketpilot.brokers.zerodha")


class RateLimiter:
    """Thread-safe simple token interval limiter."""

    def __init__(self, min_interval_seconds: float) -> None:
        self._min_interval = min_interval_seconds
        self._lock = threading.Lock()
        self._last_call = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)
            self._last_call = time.monotonic()


class ZerodhaAnalysisAdapter(BaseMarketDataAdapter):
    """Read-only personal analysis adapter for Zerodha Kite Connect v3.

    Strictly separated from PaperBroker: `paper_trading_permitted` is ALWAYS False.
    """

    source_name = "ZerodhaAnalysisAdapter"
    data_type = "LIVE_INDEX_OR_COMMODITY"
    historical_or_live = "LIVE"
    permissions_or_restrictions = (
        "ZERODHA_PERSONAL_ANALYSIS_ONLY: Live Kite data is strictly barred from PaperBroker, "
        "virtual execution, and external redistribution under Kite Connect Terms."
    )
    update_frequency = "REST snapshot / intraday candles (1-3 req/s rate limit)"
    display_status = DataStatus.ACCESS_RESTRICTED
    paper_trading_permitted = False
    is_simulated = False

    BASE_URL = "https://api.kite.trade"

    _INTERVAL_MAP = {
        "1m": "minute",
        "3m": "3minute",
        "5m": "5minute",
        "10m": "10minute",
        "15m": "15minute",
        "30m": "30minute",
        "1h": "60minute",
        "1d": "day",
    }

    def __init__(
        self,
        api_key: str,
        access_token: str,
        instruments: Dict[str, InstrumentSpec],
        personal_analysis_only: bool = True,
        session: Optional[requests.Session] = None,
        timeout_seconds: int = 12,
        max_retries: int = 3,
    ) -> None:
        self.api_key = api_key.strip()
        self.access_token = access_token.strip()
        self.instruments = instruments
        self.personal_analysis_only = personal_analysis_only
        self.session = session or requests.Session()
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

        # Documented Kite Connect v3 limits: 1 req/s quote, 3 req/s historical
        self._quote_limiter = RateLimiter(1.05)
        self._hist_limiter = RateLimiter(0.36)
        self._general_limiter = RateLimiter(0.12)
        self._instruments_cache: Dict[str, pd.DataFrame] = {}

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.access_token)

    @property
    def is_analysis_authorized(self) -> bool:
        return self.is_configured and self.personal_analysis_only

    @property
    def effective_status(self) -> DataStatus:
        return DataStatus.LIVE_DATA if self.is_analysis_authorized else DataStatus.ACCESS_RESTRICTED

    def _headers(self) -> Dict[str, str]:
        return {
            "X-Kite-Version": "3",
            "Authorization": f"token {self.api_key}:{self.access_token}",
        }

    def _request(
        self,
        method: str,
        path: str,
        limiter: RateLimiter,
        params: Optional[Any] = None,
        expect_json: bool = True,
    ) -> Any:
        if not self.is_configured:
            raise PermissionError(
                "Zerodha Kite credentials missing (KITE_API_KEY / KITE_ACCESS_TOKEN)."
            )
        if not self.personal_analysis_only:
            raise PermissionError(
                "ACCESS RESTRICTED: Set ZERODHA_PERSONAL_ANALYSIS_ONLY=true in .env to confirm "
                "personal analysis-only usage under Zerodha Kite Connect Terms."
            )

        url = f"{self.BASE_URL}{path}"
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            limiter.wait()
            try:
                resp = self.session.request(
                    method=method,
                    url=url,
                    headers=self._headers(),
                    params=params,
                    timeout=self.timeout_seconds,
                )
                if resp.status_code == 429 or resp.status_code >= 500:
                    backoff = min(8.0, 0.8 * (2**attempt))
                    logger.warning(
                        "Kite API status %s on %s; retrying in %.1fs",
                        resp.status_code,
                        path,
                        backoff,
                    )
                    time.sleep(backoff)
                    continue
                resp.raise_for_status()
                if not expect_json:
                    return resp.text
                payload = resp.json()
                if isinstance(payload, dict) and payload.get("status") == "error":
                    raise RuntimeError(
                        f"Kite API error ({payload.get('error_type')}): {payload.get('message')}"
                    )
                return payload
            except requests.RequestException as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(min(6.0, 0.7 * (2**attempt)))
                    continue
                raise RuntimeError(f"Kite API request failed for {path}: {exc}") from exc

        raise RuntimeError(f"Kite API failed after retries on {path}: {last_exc}")

    def fetch_instruments_master(self, exchange: str) -> pd.DataFrame:
        """Download and cache daily instrument master CSV for a Kite exchange."""
        if exchange in self._instruments_cache:
            return self._instruments_cache[exchange]

        csv_text = self._request(
            "GET",
            f"/instruments/{exchange}",
            limiter=self._general_limiter,
            expect_json=False,
        )
        reader = csv.DictReader(io.StringIO(csv_text))
        df = pd.DataFrame(list(reader))
        if not df.empty:
            for num_col in ["instrument_token", "lot_size"]:
                if num_col in df.columns:
                    df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
            if "strike" in df.columns:
                df["strike"] = pd.to_numeric(df["strike"], errors="coerce")
        self._instruments_cache[exchange] = df
        return df

    def resolve_instrument_token(self, instrument: str) -> int:
        spec = self.instruments.get(instrument)
        if not spec:
            raise ValueError(f"Unknown instrument '{instrument}'")
        if spec.kite_instrument_token:
            return int(spec.kite_instrument_token)

        df = self.fetch_instruments_master(spec.exchange)
        if df.empty:
            raise RuntimeError(f"Empty Kite instrument master for {spec.exchange}")

        if instrument == "SENSEX":
            match = df[(df.get("tradingsymbol") == "SENSEX") | (df.get("name") == "SENSEX")]
        elif instrument == "CRUDEOIL":
            match = df[df["name"].isin(["CRUDEOILM", "CRUDEOIL"]) & (df["instrument_type"] == "FUT")]
            if not match.empty and "expiry" in match.columns:
                match = match.sort_values("expiry")
        else:
            symbol_part = (spec.kite_spot_symbol or "").split(":")[-1]
            match = df[df["tradingsymbol"] == symbol_part]

        if match.empty:
            raise LookupError(f"Could not resolve Kite instrument_token for {instrument}")
        return int(match.iloc[0]["instrument_token"])

    def fetch_ohlcv(
        self, instrument: str, timeframe: str = "15m", limit: int = 300
    ) -> pd.DataFrame:
        if instrument == "BTCINR":
            raise PermissionError(
                "Zerodha does not list cryptocurrencies (BTCINR); use CoinDCXMarketData."
            )
        kite_interval = self._INTERVAL_MAP.get(timeframe)
        if not kite_interval:
            raise ValueError(f"Unsupported Kite timeframe '{timeframe}'")

        token = self.resolve_instrument_token(instrument)
        to_dt = now_ist()
        days_back = 10 if timeframe in {"5m", "15m"} else 35
        from_dt = to_dt - timedelta(days=days_back)

        payload = self._request(
            "GET",
            f"/instruments/historical/{token}/{kite_interval}",
            limiter=self._hist_limiter,
            params={
                "from": from_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "to": to_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "continuous": 0,
                "oi": 1 if instrument == "CRUDEOIL" else 0,
            },
        )
        candles = payload.get("data", {}).get("candles", [])
        if not candles:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

        rows = []
        for c in candles:
            ts = ensure_ist(datetime.fromisoformat(str(c[0])))
            row = {
                "timestamp": ts,
                "open": float(c[1]),
                "high": float(c[2]),
                "low": float(c[3]),
                "close": float(c[4]),
                "volume": float(c[5]) if len(c) > 5 else 0.0,
            }
            if len(c) > 6:
                row["oi"] = float(c[6])
            rows.append(row)
        return pd.DataFrame(rows).tail(limit).reset_index(drop=True)

    def fetch_quotes(self, exchange_symbols: List[str]) -> Dict[str, Any]:
        """Batch fetch full market quotes via GET /quote (max 250-500 symbols)."""
        if not exchange_symbols:
            return {}
        results: Dict[str, Any] = {}
        for idx in range(0, len(exchange_symbols), 250):
            batch = exchange_symbols[idx : idx + 250]
            params = [("i", sym) for sym in batch]
            payload = self._request("GET", "/quote", limiter=self._quote_limiter, params=params)
            results.update(payload.get("data", {}))
        return results

    def fetch_option_chain(
        self, instrument: str, spot_price: Optional[float] = None
    ) -> List[OptionContract]:
        """Build personal-analysis option chain without inventing unavailable Greeks/IV."""
        spec = self.instruments.get(instrument)
        if not spec or spec.instrument_type != "INDEX_OPTIONS":
            return []

        master = self.fetch_instruments_master(spec.derivatives_exchange)
        if master.empty:
            return []

        underlying_name = "NIFTY" if instrument == "NIFTY50" else "SENSEX"
        opts = master[
            (master["name"] == underlying_name)
            & (master["instrument_type"].isin(["CE", "PE"]))
        ].copy()
        if opts.empty:
            return []

        nearest_expiry = sorted(opts["expiry"].dropna().unique())[0]
        opts = opts[opts["expiry"] == nearest_expiry]

        if spot_price is None and spec.kite_spot_symbol:
            spot_q = self.fetch_quotes([spec.kite_spot_symbol])
            spot_price = float(spot_q.get(spec.kite_spot_symbol, {}).get("last_price", 0.0))

        if spot_price and spot_price > 0:
            opts["dist"] = (opts["strike"] - spot_price).abs()
            strikes = sorted(opts.sort_values("dist")["strike"].unique()[:11])
            opts = opts[opts["strike"].isin(strikes)]

        symbols = [f"{spec.derivatives_exchange}:{s}" for s in opts["tradingsymbol"].tolist()]
        quotes = self.fetch_quotes(symbols)

        contracts: List[OptionContract] = []
        for _, row in opts.iterrows():
            key = f"{spec.derivatives_exchange}:{row['tradingsymbol']}"
            q = quotes.get(key)
            if not q:
                continue
            depth = q.get("depth", {})
            bids = depth.get("buy") or []
            asks = depth.get("sell") or []
            ltp = q.get("last_price")
            bid = float(bids[0]["price"]) if bids and bids[0].get("price") else None
            ask = float(asks[0]["price"]) if asks and asks[0].get("price") else None

            # Kite /quote provides LTP, bid/ask depth, volume, and OI — NOT Greeks or IV.
            # Never invent unavailable fields: leave unavailable Greeks/IV as None.
            contracts.append(
                OptionContract(
                    underlying=instrument,
                    expiry=str(row["expiry"]),
                    strike=float(row["strike"]),
                    option_type=str(row["instrument_type"]),
                    tradingsymbol=str(row["tradingsymbol"]),
                    ltp=float(ltp) if ltp is not None else None,
                    bid=bid,
                    ask=ask,
                    oi=int(q["oi"]) if q.get("oi") is not None else None,
                    oi_change=None,
                    volume=int(q["volume"]) if q.get("volume") is not None else None,
                    iv=None,
                    delta=None,
                    gamma=None,
                    theta=None,
                    vega=None,
                    lot_size=int(row.get("lot_size") or spec.lot_size),
                    is_simulated=False,
                    data_source=self.source_name,
                )
            )
        return contracts

    def health_check(self) -> Dict[str, str]:
        if not self.is_configured:
            st = "ACCESS_RESTRICTED (Missing Kite API credentials)"
        elif not self.personal_analysis_only:
            st = "ACCESS_RESTRICTED (Personal-analysis acknowledgement not set)"
        else:
            st = "PERSONAL_ANALYSIS_READY (PaperBroker Blocked)"
        return {
            "adapter": self.source_name,
            "status": st,
            "display_status": self.effective_status.value,
            "paper_trading_permitted": "False",
            "permissions": self.permissions_or_restrictions,
        }


# Backward-compatible alias
ZerodhaKiteAdapter = ZerodhaAnalysisAdapter
