"""Technical indicator suite and multi-timeframe market structure analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from marketpilot.config import StrategyConfig
from marketpilot.models import MarketTrend


@dataclass
class SupportResistanceLevels:
    supports: List[float]
    resistances: List[float]
    nearest_support: Optional[float]
    nearest_resistance: Optional[float]


@dataclass
class BreakoutState:
    breakout_up: bool
    breakdown_down: bool
    level: Optional[float]
    volume_confirmed: bool
    description: str


def compute_indicators(
    df: pd.DataFrame, cfg: Optional[StrategyConfig] = None
) -> pd.DataFrame:
    """Compute all required technical indicators purely causally on OHLCV candles."""
    c = cfg or StrategyConfig()
    out = df.copy().reset_index(drop=True)
    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    vol = out["volume"].astype(float)

    # EMAs: 9, 21, 50
    out["ema_9"] = close.ewm(span=c.ema_fast, adjust=False).mean()
    out["ema_21"] = close.ewm(span=c.ema_mid, adjust=False).mean()
    out["ema_50"] = close.ewm(span=c.ema_slow, adjust=False).mean()

    # Wilder's RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / c.rsi_period, min_periods=c.rsi_period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / c.rsi_period, min_periods=c.rsi_period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out["rsi"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # MACD (12, 26, 9)
    ema_macd_fast = close.ewm(span=c.macd_fast, adjust=False).mean()
    ema_macd_slow = close.ewm(span=c.macd_slow, adjust=False).mean()
    out["macd"] = ema_macd_fast - ema_macd_slow
    out["macd_signal"] = out["macd"].ewm(span=c.macd_signal, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    # Session-anchored VWAP (resets each IST calendar date)
    typical_price = (high + low + close) / 3.0
    tp_vol = typical_price * vol
    if "timestamp" in out.columns and pd.api.types.is_datetime64_any_dtype(out["timestamp"]):
        session_dates = out["timestamp"].dt.date
        cum_tp_vol = tp_vol.groupby(session_dates).cumsum()
        cum_vol = vol.groupby(session_dates).cumsum().replace(0.0, np.nan)
    else:
        cum_tp_vol = tp_vol.cumsum()
        cum_vol = vol.cumsum().replace(0.0, np.nan)
    out["vwap"] = (cum_tp_vol / cum_vol).fillna(typical_price)

    # True Range & Wilder's ATR
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["tr"] = tr
    out["atr"] = tr.ewm(alpha=1.0 / c.atr_period, min_periods=c.atr_period, adjust=False).mean()
    out["atr_pct"] = (out["atr"] / close.replace(0.0, np.nan)) * 100.0

    # Bollinger Bands (20, 2.0)
    bb_mid = close.rolling(window=c.bb_period, min_periods=1).mean()
    bb_std = close.rolling(window=c.bb_period, min_periods=1).std(ddof=0).fillna(0.0)
    out["bb_mid"] = bb_mid
    out["bb_upper"] = bb_mid + c.bb_std * bb_std
    out["bb_lower"] = bb_mid - c.bb_std * bb_std
    out["bb_width"] = ((out["bb_upper"] - out["bb_lower"]) / bb_mid.replace(0.0, np.nan)) * 100.0
    band_span = (out["bb_upper"] - out["bb_lower"]).replace(0.0, np.nan)
    out["bb_pct_b"] = ((close - out["bb_lower"]) / band_span).fillna(0.5)

    # ADX +DI / -DI (14)
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_smooth = tr.ewm(alpha=1.0 / c.adx_period, min_periods=c.adx_period, adjust=False).mean()
    plus_di = 100.0 * (
        pd.Series(plus_dm, index=out.index)
        .ewm(alpha=1.0 / c.adx_period, min_periods=c.adx_period, adjust=False)
        .mean()
        / atr_smooth.replace(0.0, np.nan)
    )
    minus_di = 100.0 * (
        pd.Series(minus_dm, index=out.index)
        .ewm(alpha=1.0 / c.adx_period, min_periods=c.adx_period, adjust=False)
        .mean()
        / atr_smooth.replace(0.0, np.nan)
    )
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    out["plus_di"] = plus_di.fillna(0.0)
    out["minus_di"] = minus_di.fillna(0.0)
    out["adx"] = dx.ewm(alpha=1.0 / c.adx_period, min_periods=c.adx_period, adjust=False).mean().fillna(0.0)

    # Volume analysis & OBV
    out["volume_sma"] = vol.rolling(window=c.volume_sma_period, min_periods=1).mean()
    out["volume_ratio"] = (vol / out["volume_sma"].replace(0.0, np.nan)).fillna(1.0)
    direction_sign = np.sign(close.diff().fillna(0.0))
    out["obv"] = (direction_sign * vol).cumsum()

    return out


def detect_support_resistance(
    df: pd.DataFrame, lookback: int = 50, pivot_window: int = 2
) -> SupportResistanceLevels:
    """Identify pivot-based support and resistance zones strictly from historical bars."""
    if df.empty or len(df) < 10:
        return SupportResistanceLevels([], [], None, None)

    window_df = df.tail(lookback).reset_index(drop=True)
    current_price = float(window_df["close"].iloc[-1])
    highs = window_df["high"].values
    lows = window_df["low"].values

    raw_res: List[float] = []
    raw_sup: List[float] = []

    for i in range(pivot_window, len(window_df) - pivot_window):
        local_highs = highs[i - pivot_window : i + pivot_window + 1]
        local_lows = lows[i - pivot_window : i + pivot_window + 1]
        if highs[i] == np.max(local_highs):
            raw_res.append(float(highs[i]))
        if lows[i] == np.min(local_lows):
            raw_sup.append(float(lows[i]))

    # Include recent swing bounds as fallback levels
    if not raw_res:
        raw_res.append(float(np.max(highs[:-1])) if len(highs) > 1 else float(highs[-1]))
    if not raw_sup:
        raw_sup.append(float(np.min(lows[:-1])) if len(lows) > 1 else float(lows[-1]))

    def _cluster(levels: List[float], tol_pct: float = 0.0025) -> List[float]:
        if not levels:
            return []
        sorted_lvls = sorted(levels)
        clusters: List[List[float]] = [[sorted_lvls[0]]]
        for lvl in sorted_lvls[1:]:
            if abs(lvl - clusters[-1][-1]) / max(1e-6, clusters[-1][-1]) <= tol_pct:
                clusters[-1].append(lvl)
            else:
                clusters.append([lvl])
        return [round(float(np.mean(cl)), 2) for cl in clusters]

    all_levels = _cluster(raw_res + raw_sup)
    supports = sorted([lvl for lvl in all_levels if lvl < current_price], reverse=True)
    resistances = sorted([lvl for lvl in all_levels if lvl > current_price])

    return SupportResistanceLevels(
        supports=supports[:5],
        resistances=resistances[:5],
        nearest_support=supports[0] if supports else round(float(np.min(lows)), 2),
        nearest_resistance=resistances[0] if resistances else round(float(np.max(highs)), 2),
    )


def detect_breakout_breakdown(
    df: pd.DataFrame, sr: SupportResistanceLevels, volume_threshold: float = 1.2
) -> BreakoutState:
    """Detect price breakout above resistance or breakdown below support on closed bars."""
    if len(df) < 5:
        return BreakoutState(False, False, None, False, "Insufficient bars for breakout analysis.")

    # Use prior bars' range excluding current bar for non-tautological resistance/support
    prior = df.iloc[:-1]
    recent_high = float(prior["high"].tail(20).max())
    recent_low = float(prior["low"].tail(20).min())
    last = df.iloc[-1]
    prev = df.iloc[-2]
    close_now = float(last["close"])
    close_prev = float(prev["close"])
    vol_ratio = float(last.get("volume_ratio", 1.0))
    vol_ok = vol_ratio >= volume_threshold

    if close_now > recent_high and close_prev <= recent_high:
        return BreakoutState(
            breakout_up=True,
            breakdown_down=False,
            level=round(recent_high, 2),
            volume_confirmed=vol_ok,
            description=f"Upside breakout above 20-bar high {recent_high:.2f} (vol ratio {vol_ratio:.2f}x).",
        )
    if close_now < recent_low and close_prev >= recent_low:
        return BreakoutState(
            breakout_up=False,
            breakdown_down=True,
            level=round(recent_low, 2),
            volume_confirmed=vol_ok,
            description=f"Downside breakdown below 20-bar low {recent_low:.2f} (vol ratio {vol_ratio:.2f}x).",
        )

    bb_upper = float(last.get("bb_upper", close_now))
    bb_lower = float(last.get("bb_lower", close_now))
    if close_now > bb_upper and vol_ok:
        return BreakoutState(
            breakout_up=True,
            breakdown_down=False,
            level=round(bb_upper, 2),
            volume_confirmed=True,
            description=f"Bollinger upper band expansion ({close_now:.2f} > {bb_upper:.2f}, vol {vol_ratio:.2f}x).",
        )
    if close_now < bb_lower and vol_ok:
        return BreakoutState(
            breakout_up=False,
            breakdown_down=True,
            level=round(bb_lower, 2),
            volume_confirmed=True,
            description=f"Bollinger lower band breakdown ({close_now:.2f} < {bb_lower:.2f}, vol {vol_ratio:.2f}x).",
        )

    return BreakoutState(
        breakout_up=False,
        breakdown_down=False,
        level=sr.nearest_resistance if close_now >= float(last.get("ema_21", close_now)) else sr.nearest_support,
        volume_confirmed=vol_ok,
        description="No fresh breakout/breakdown; trading inside range.",
    )


def classify_timeframe_trend(df_ind: pd.DataFrame) -> Tuple[MarketTrend, str]:
    """Classify trend for a single timeframe indicator frame."""
    if df_ind.empty:
        return MarketTrend.UNKNOWN, "No bars"
    last = df_ind.iloc[-1]
    ema9 = float(last["ema_9"])
    ema21 = float(last["ema_21"])
    ema50 = float(last["ema_50"])
    close = float(last["close"])
    adx = float(last["adx"])
    atr_pct = float(last.get("atr_pct", 0.0))

    if atr_pct >= 1.8 and adx < 20:
        return MarketTrend.HIGH_VOLATILITY, f"High ATR% ({atr_pct:.2f}%) with weak ADX ({adx:.1f})"
    if ema9 > ema21 > ema50 and close > ema21 and adx >= 18:
        return MarketTrend.BULLISH, f"Bullish EMA stack (9>21>50) & ADX {adx:.1f}"
    if ema9 < ema21 < ema50 and close < ema21 and adx >= 18:
        return MarketTrend.BEARISH, f"Bearish EMA stack (9<21<50) & ADX {adx:.1f}"
    if close > ema21 and ema9 > ema21:
        return MarketTrend.BULLISH, f"Short-term bullish bias (close & EMA9 > EMA21)"
    if close < ema21 and ema9 < ema21:
        return MarketTrend.BEARISH, f"Short-term bearish bias (close & EMA9 < EMA21)"
    return MarketTrend.SIDEWAYS, f"Mixed EMAs with ADX {adx:.1f}"


def compute_multi_timeframe_context(
    frames: Dict[str, pd.DataFrame], cfg: Optional[StrategyConfig] = None
) -> Dict[str, Dict[str, str]]:
    """Evaluate 5m, 15m, and 1h trend states and return structured summary."""
    summary: Dict[str, Dict[str, str]] = {}
    for tf, raw in frames.items():
        if raw is None or len(raw) < 20:
            summary[tf] = {"trend": MarketTrend.UNKNOWN.value, "detail": "Insufficient bars"}
            continue
        ind = compute_indicators(raw, cfg)
        trend, detail = classify_timeframe_trend(ind)
        summary[tf] = {"trend": trend.value, "detail": detail}
    return summary
