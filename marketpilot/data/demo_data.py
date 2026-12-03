"""Clearly labelled deterministic demo data & sample CSV generator for offline research."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from marketpilot.data.base import BaseMarketDataAdapter
from marketpilot.models import DataStatus, OptionContract
from marketpilot.utils.time_utils import IST, ensure_ist, now_ist, timeframe_to_minutes


class DemoMarketDataAdapter(BaseMarketDataAdapter):
    """Generates clearly labelled deterministic synthetic OHLCV & indicative option chains.

    Permitted ONLY for DEMO / research & PaperBroker simulation.
    Never displayed as live market prices or silently substituted in LIVE mode.
    """

    source_name = "DemoMarketData"
    data_type = "SYNTHETIC_DEMO_OHLCV"
    historical_or_live = "DEMO"
    permissions_or_restrictions = (
        "SYNTHETIC_DEMO_ONLY: Authorized for research & PaperBroker simulation; "
        "not real market prices."
    )
    update_frequency = "Deterministic synthetic (5m/15m/1h)"
    display_status = DataStatus.DEMO_DATA
    paper_trading_permitted = True
    is_simulated = True

    _PROFILES: Dict[str, Dict[str, float]] = {
        "NIFTY50": {
            "base": 24450.0,
            "drift": 0.00018,
            "tail_mult": 1.35,
            "vol": 0.0012,
            "vol_base": 180000.0,
            "step": 50.0,
            "lot": 65,
        },
        "SENSEX": {
            "base": 80600.0,
            "drift": 0.00016,
            "tail_mult": -1.45,
            "vol": 0.0011,
            "vol_base": 95000.0,
            "step": 100.0,
            "lot": 20,
        },
        "CRUDEOIL": {
            "base": 5880.0,
            "drift": 0.00014,
            "tail_mult": 1.15,
            "vol": 0.0018,
            "vol_base": 12500.0,
            "step": 50.0,
            "lot": 10,
        },
        "BTCINR": {
            "base": 8240000.0,
            "drift": 0.00019,
            "tail_mult": 1.35,
            "vol": 0.0026,
            "vol_base": 42.0,
            "step": 50000.0,
            "lot": 1,
        },
    }

    def __init__(self, seed: int = 42, reference_time: Optional[datetime] = None) -> None:
        self.seed = seed
        self.reference_time = ensure_ist(reference_time) if reference_time else None

    def _build_timestamps(
        self, instrument: str, timeframe: str, limit: int
    ) -> List[datetime]:
        tf_min = timeframe_to_minutes(timeframe)
        end = self.reference_time or now_ist()
        aligned_minute = (end.minute // tf_min) * tf_min if tf_min < 60 else 0
        cursor = end.replace(minute=aligned_minute, second=0, microsecond=0)
        if tf_min >= 60:
            cursor = cursor.replace(minute=0)

        timestamps: List[datetime] = []
        if instrument == "BTCINR":
            for i in range(limit):
                timestamps.append(cursor - timedelta(minutes=tf_min * i))
            return list(reversed(timestamps))

        open_h, open_m = (9, 0) if instrument == "CRUDEOIL" else (9, 15)
        close_h, close_m = (23, 30) if instrument == "CRUDEOIL" else (15, 30)

        probe = cursor
        guard = 0
        while len(timestamps) < limit and guard < limit * 25:
            guard += 1
            if probe.weekday() < 5:
                hm = probe.hour * 60 + probe.minute
                if (open_h * 60 + open_m) <= hm <= (close_h * 60 + close_m):
                    timestamps.append(probe)
            probe -= timedelta(minutes=tf_min)
        return list(reversed(timestamps))

    def fetch_ohlcv(
        self, instrument: str, timeframe: str = "15m", limit: int = 300
    ) -> pd.DataFrame:
        if instrument not in self._PROFILES:
            raise ValueError(f"Unsupported demo instrument: {instrument}")

        tf_min = timeframe_to_minutes(timeframe)
        mult = max(1, tf_min // 5)
        base_bars = limit * mult + 20
        base_df = self._generate_5m_series(instrument, base_bars)
        if timeframe == "5m":
            return base_df.tail(limit).reset_index(drop=True)

        rule = f"{tf_min}min"
        indexed = base_df.set_index("timestamp")
        resampled = (
            indexed.resample(rule, label="left", closed="left")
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
        return resampled.tail(limit).reset_index(drop=True)

    def _generate_5m_series(self, instrument: str, count: int) -> pd.DataFrame:
        prof = self._PROFILES[instrument]
        inst_seed = self.seed + sum(ord(c) for c in instrument) * 17
        rng = np.random.default_rng(inst_seed)
        timestamps = self._build_timestamps(instrument, "5m", count)

        n = len(timestamps)
        prices = [prof["base"]]
        for i in range(1, n):
            phase = i / max(1, n)
            if phase < 0.35:
                regime_drift = prof["drift"] * 0.45
            elif phase < 0.65:
                regime_drift = -prof["drift"] * 0.65
            elif phase < 0.87:
                regime_drift = prof["drift"] * 0.15
            else:
                # Controlled directional trend keeping RSI realistic (not runaway > 80)
                regime_drift = prof["drift"] * prof["tail_mult"]

            wave = 0.00055 * math.sin(i / 10.0)
            shock = float(rng.normal(0.0, prof["vol"] * 0.65))
            ret = regime_drift + wave + shock
            prices.append(max(1.0, prices[-1] * (1.0 + ret)))

        rows = []
        for i, ts in enumerate(timestamps):
            close = float(prices[i])
            open_p = float(prices[i - 1]) if i > 0 else close * (1.0 - prof["drift"])
            wick_scale = prof["vol"] * (1.1 if i > int(n * 0.88) else 0.7)
            high = max(open_p, close) * (1.0 + abs(float(rng.normal(0.0, wick_scale))))
            low = max(0.5, min(open_p, close) * (1.0 - abs(float(rng.normal(0.0, wick_scale)))))
            vol_boost = 1.55 if i > int(n * 0.90) else 1.0
            volume = float(prof["vol_base"] * vol_boost * rng.uniform(0.75, 1.45))

            rows.append(
                {
                    "timestamp": ts,
                    "open": round(open_p, 2),
                    "high": round(high, 2),
                    "low": round(low, 2),
                    "close": round(close, 2),
                    "volume": round(volume, 4 if instrument == "BTCINR" else 0),
                }
            )
        return pd.DataFrame(rows)

    def fetch_option_chain(
        self, instrument: str, spot_price: Optional[float] = None
    ) -> List[OptionContract]:
        if instrument not in {"NIFTY50", "SENSEX"}:
            return []

        prof = self._PROFILES[instrument]
        if spot_price is None:
            df = self.fetch_ohlcv(instrument, "15m", limit=80)
            spot_price = float(df["close"].iloc[-1])

        step = prof["step"]
        lot_size = int(prof["lot"])
        atm = round(spot_price / step) * step
        now = self.reference_time or now_ist()
        days_ahead = (3 - now.weekday()) % 7
        if days_ahead == 0:
            days_ahead = 7
        expiry_dt = now + timedelta(days=days_ahead)
        expiry_str = expiry_dt.strftime("%Y-%m-%d")
        exp_code = expiry_dt.strftime("%y%b").upper()

        contracts: List[OptionContract] = []
        base_iv = 13.8 if instrument == "NIFTY50" else 14.4
        prefix = "NIFTY" if instrument == "NIFTY50" else "SENSEX"

        for k in range(-5, 6):
            strike = float(atm + k * step)
            moneyness = (spot_price - strike) / max(1.0, spot_price)
            time_value = max(12.0, spot_price * 0.0042 * math.exp(-abs(k) * 0.28))

            ce_intrinsic = max(0.0, spot_price - strike)
            ce_ltp = round(ce_intrinsic + time_value, 2)
            ce_spread = max(0.5, round(ce_ltp * 0.006, 2))
            ce_delta = round(max(0.08, min(0.92, 0.50 + moneyness * 12.0)), 3)
            ce_gamma = round(0.0004 * math.exp(-abs(k) * 0.35), 5)
            ce_vega = round(max(1.2, 8.5 * math.exp(-abs(k) * 0.25)), 2)
            ce_oi = int(1200000 + max(0, 5 - abs(k)) * 450000 + (k > 0) * 600000)
            ce_oi_chg = int((120000 if k >= 0 else -45000) * math.exp(-abs(k) * 0.2))
            ce_vol = int(ce_oi * 0.35)
            contracts.append(
                OptionContract(
                    underlying=instrument,
                    expiry=expiry_str,
                    strike=strike,
                    option_type="CE",
                    tradingsymbol=f"{prefix}{exp_code}{int(strike)}CE",
                    ltp=ce_ltp,
                    bid=round(max(0.05, ce_ltp - ce_spread / 2), 2),
                    ask=round(ce_ltp + ce_spread / 2, 2),
                    oi=ce_oi,
                    oi_change=ce_oi_chg,
                    volume=ce_vol,
                    iv=round(base_iv + abs(k) * 0.45, 2),
                    delta=ce_delta,
                    gamma=ce_gamma,
                    theta=round(-time_value * 0.14, 2),
                    vega=ce_vega,
                    lot_size=lot_size,
                    is_simulated=True,
                    data_source=self.source_name,
                )
            )

            pe_intrinsic = max(0.0, strike - spot_price)
            pe_ltp = round(pe_intrinsic + time_value, 2)
            pe_spread = max(0.5, round(pe_ltp * 0.006, 2))
            pe_delta = round(-max(0.08, min(0.92, 0.50 - moneyness * 12.0)), 3)
            pe_oi = int(1250000 + max(0, 5 - abs(k)) * 420000 + (k < 0) * 650000)
            pe_oi_chg = int((145000 if k <= 0 else -30000) * math.exp(-abs(k) * 0.2))
            pe_vol = int(pe_oi * 0.33)
            contracts.append(
                OptionContract(
                    underlying=instrument,
                    expiry=expiry_str,
                    strike=strike,
                    option_type="PE",
                    tradingsymbol=f"{prefix}{exp_code}{int(strike)}PE",
                    ltp=pe_ltp,
                    bid=round(max(0.05, pe_ltp - pe_spread / 2), 2),
                    ask=round(pe_ltp + pe_spread / 2, 2),
                    oi=pe_oi,
                    oi_change=pe_oi_chg,
                    volume=pe_vol,
                    iv=round(base_iv + 0.6 + abs(k) * 0.5, 2),
                    delta=pe_delta,
                    gamma=ce_gamma,
                    theta=round(-time_value * 0.14, 2),
                    vega=ce_vega,
                    lot_size=lot_size,
                    is_simulated=True,
                    data_source=self.source_name,
                )
            )
        return contracts


# Alias matching standardized adapter naming
DemoMarketData = DemoMarketDataAdapter


def export_demo_samples(samples_dir: str | Path = "data/samples", bars: int = 300) -> Dict[str, Path]:
    """Export bundled deterministic sample CSVs for offline CSV-mode testing."""
    out_dir = Path(samples_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fixed_ref = datetime(2026, 12, 2, 15, 15, tzinfo=IST)
    adapter = DemoMarketDataAdapter(seed=42, reference_time=fixed_ref)
    paths: Dict[str, Path] = {}
    for sym in ["NIFTY50", "SENSEX", "CRUDEOIL", "BTCINR"]:
        df = adapter.fetch_ohlcv(sym, timeframe="5m", limit=bars * 3)
        p = out_dir / f"{sym.lower()}_5m_sample.csv"
        df.to_csv(p, index=False)
        paths[sym] = p
    return paths
