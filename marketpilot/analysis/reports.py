"""Structured Analysis-Only reporting for MarketPilot AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from marketpilot.config import StrategyConfig
from marketpilot.data.base import MarketBundle
from marketpilot.indicators.technical import (
    classify_timeframe_trend,
    compute_indicators,
    compute_multi_timeframe_context,
    detect_breakout_breakdown,
    detect_support_resistance,
)
from marketpilot.models import DataStatus, InstrumentSpec, MarketTrend


@dataclass
class AnalysisReport:
    """Read-only market observation report (NEVER calls PaperBroker)."""

    instrument: str
    display_name: str
    latest_timestamp: Optional[datetime]
    data_source: str
    display_status: DataStatus
    market_trend: MarketTrend
    momentum: str
    volatility: str
    support_levels: List[float]
    resistance_levels: List[float]
    indicator_readings: Dict[str, Any]
    multi_timeframe: Dict[str, Dict[str, str]]
    bullish_observations: List[str]
    bearish_observations: List[str]
    data_quality: str
    analysis_limitations: List[str]
    linked_to_paper_broker: bool = False  # Enforced architectural separation
    mode_label: str = "ANALYSIS ONLY"
    extra: Dict[str, Any] = field(default_factory=dict)


class BaseInstrumentAnalyzer:
    """Computes full indicator & structural observations without generating broker orders."""

    def __init__(self, strategy_cfg: Optional[StrategyConfig] = None) -> None:
        self.strategy_cfg = strategy_cfg or StrategyConfig()

    def build_report(
        self,
        spec: InstrumentSpec,
        bundle: MarketBundle,
        extra_limitations: Optional[List[str]] = None,
    ) -> AnalysisReport:
        primary_tf = self.strategy_cfg.primary_timeframe
        df = bundle.frames.get(primary_tf)
        if (df is None or df.empty) and bundle.frames:
            primary_tf = next(iter(bundle.frames.keys()))
            df = bundle.frames[primary_tf]

        limitations = list(extra_limitations or [])
        limitations.append(
            f"Source permissions: {bundle.declaration.permissions_or_restrictions}"
        )
        if bundle.declaration.display_status == DataStatus.LIVE_DATA:
            limitations.append(
                "Analysis-Only mode: live observations are strictly disconnected from PaperBroker."
            )

        if not bundle.validation.is_valid or df is None or len(df) < 20:
            return AnalysisReport(
                instrument=spec.symbol,
                display_name=spec.display_name,
                latest_timestamp=bundle.validation.latest_timestamp,
                data_source=bundle.data_source,
                display_status=bundle.display_status,
                market_trend=MarketTrend.UNKNOWN,
                momentum="UNAVAILABLE",
                volatility="UNAVAILABLE",
                support_levels=[],
                resistance_levels=[],
                indicator_readings={},
                multi_timeframe={},
                bullish_observations=[],
                bearish_observations=[],
                data_quality=f"{bundle.validation.status.value}: "
                + ("; ".join(bundle.validation.issues) or "No valid data"),
                analysis_limitations=limitations,
                linked_to_paper_broker=False,
            )

        ind = compute_indicators(df, self.strategy_cfg)
        last = ind.iloc[-1]
        sr = detect_support_resistance(ind, lookback=self.strategy_cfg.sr_lookback_bars)
        breakout = detect_breakout_breakdown(ind, sr)
        mtf = compute_multi_timeframe_context(bundle.frames, self.strategy_cfg)
        trend, trend_detail = classify_timeframe_trend(ind)

        close = float(last["close"])
        ema9 = float(last["ema_9"])
        ema21 = float(last["ema_21"])
        ema50 = float(last["ema_50"])
        rsi = float(last["rsi"])
        macd = float(last["macd"])
        macd_sig = float(last["macd_signal"])
        macd_hist = float(last["macd_hist"])
        vwap = float(last["vwap"])
        atr = float(last["atr"])
        atr_pct = float(last["atr_pct"])
        adx = float(last["adx"])
        plus_di = float(last["plus_di"])
        minus_di = float(last["minus_di"])
        bb_u = float(last["bb_upper"])
        bb_m = float(last["bb_mid"])
        bb_l = float(last["bb_lower"])
        bb_width = float(last["bb_width"])
        vol_ratio = float(last["volume_ratio"])

        if rsi >= 60 and macd_hist > 0:
            momentum = f"POSITIVE (RSI {rsi:.1f}, MACD hist +{macd_hist:.2f})"
        elif rsi <= 40 and macd_hist < 0:
            momentum = f"NEGATIVE (RSI {rsi:.1f}, MACD hist {macd_hist:.2f})"
        elif macd_hist > 0:
            momentum = f"MILD_POSITIVE (RSI {rsi:.1f}, MACD hist +{macd_hist:.2f})"
        elif macd_hist < 0:
            momentum = f"MILD_NEGATIVE (RSI {rsi:.1f}, MACD hist {macd_hist:.2f})"
        else:
            momentum = f"NEUTRAL (RSI {rsi:.1f})"

        if atr_pct >= 1.5 or bb_width >= 3.5:
            volatility = f"ELEVATED (ATR% {atr_pct:.2f}%, BB Width {bb_width:.2f}%)"
        elif atr_pct <= 0.45:
            volatility = f"LOW / COMPRESSED (ATR% {atr_pct:.2f}%, BB Width {bb_width:.2f}%)"
        else:
            volatility = f"MODERATE (ATR% {atr_pct:.2f}%, BB Width {bb_width:.2f}%)"

        bull_obs: List[str] = []
        bear_obs: List[str] = []

        if ema9 > ema21 > ema50:
            bull_obs.append(f"EMA stack aligned bullish (9:{ema9:.1f} > 21:{ema21:.1f} > 50:{ema50:.1f}).")
        elif ema9 < ema21 < ema50:
            bear_obs.append(f"EMA stack aligned bearish (9:{ema9:.1f} < 21:{ema21:.1f} < 50:{ema50:.1f}).")
        else:
            if close > ema21:
                bull_obs.append(f"Spot ({close:.2f}) holding above EMA21 ({ema21:.2f}).")
            else:
                bear_obs.append(f"Spot ({close:.2f}) trading below EMA21 ({ema21:.2f}).")

        if close > vwap:
            bull_obs.append(f"Price above session VWAP ({vwap:.2f}).")
        else:
            bear_obs.append(f"Price below session VWAP ({vwap:.2f}).")

        if macd > macd_sig:
            bull_obs.append(f"MACD ({macd:.2f}) above signal ({macd_sig:.2f}).")
        else:
            bear_obs.append(f"MACD ({macd:.2f}) below signal ({macd_sig:.2f}).")

        if rsi > 70:
            bear_obs.append(f"RSI overbought ({rsi:.1f} > 70) — pullback/exhaustion risk.")
        elif rsi < 30:
            bull_obs.append(f"RSI oversold ({rsi:.1f} < 30) — bounce potential.")
        elif rsi > 52:
            bull_obs.append(f"RSI in bullish momentum zone ({rsi:.1f}).")
        elif rsi < 48:
            bear_obs.append(f"RSI in bearish momentum zone ({rsi:.1f}).")

        if adx >= 20:
            if plus_di > minus_di:
                bull_obs.append(f"ADX {adx:.1f} confirms directional strength (+DI {plus_di:.1f} > -DI {minus_di:.1f}).")
            else:
                bear_obs.append(f"ADX {adx:.1f} confirms downward directional strength (-DI {minus_di:.1f} > +DI {plus_di:.1f}).")

        if breakout.breakout_up:
            bull_obs.append(breakout.description)
        elif breakout.breakdown_down:
            bear_obs.append(breakout.description)

        if vol_ratio >= 1.25:
            if close >= float(last["open"]):
                bull_obs.append(f"Above-average buying volume ({vol_ratio:.2f}x 20-bar SMA).")
            else:
                bear_obs.append(f"Above-average selling volume ({vol_ratio:.2f}x 20-bar SMA).")

        readings = {
            "timeframe": primary_tf,
            "close": round(close, 2),
            "ema_9": round(ema9, 2),
            "ema_21": round(ema21, 2),
            "ema_50": round(ema50, 2),
            "rsi_14": round(rsi, 2),
            "macd": round(macd, 2),
            "macd_signal": round(macd_sig, 2),
            "macd_hist": round(macd_hist, 2),
            "vwap": round(vwap, 2),
            "atr_14": round(atr, 2),
            "atr_pct": round(atr_pct, 3),
            "adx_14": round(adx, 2),
            "plus_di": round(plus_di, 2),
            "minus_di": round(minus_di, 2),
            "bb_upper": round(bb_u, 2),
            "bb_mid": round(bb_m, 2),
            "bb_lower": round(bb_l, 2),
            "bb_width_pct": round(bb_width, 2),
            "volume_ratio": round(vol_ratio, 2),
            "breakout_state": breakout.description,
            "trend_detail": trend_detail,
        }

        quality = (
            f"{bundle.validation.status.value} ({bundle.validation.bar_count} bars, "
            f"missing_intra_bars={bundle.validation.missing_bars_detected})"
        )

        return AnalysisReport(
            instrument=spec.symbol,
            display_name=spec.display_name,
            latest_timestamp=bundle.validation.latest_timestamp,
            data_source=bundle.data_source,
            display_status=bundle.display_status,
            market_trend=trend,
            momentum=momentum,
            volatility=volatility,
            support_levels=sr.supports,
            resistance_levels=sr.resistances,
            indicator_readings=readings,
            multi_timeframe=mtf,
            bullish_observations=bull_obs,
            bearish_observations=bear_obs,
            data_quality=quality,
            analysis_limitations=limitations,
            linked_to_paper_broker=False,
            extra=dict(bundle.extra_metadata),
        )
