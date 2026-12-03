"""Modular strategy suite with transparent scoring & provenance tagging."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd

from marketpilot.config import StrategyConfig
from marketpilot.indicators.technical import (
    classify_timeframe_trend,
    compute_indicators,
    compute_multi_timeframe_context,
    detect_breakout_breakdown,
    detect_support_resistance,
)
from marketpilot.models import (
    DataStatus,
    Direction,
    InstrumentSpec,
    MarketTrend,
    OptionContract,
    TradeSignal,
)
from marketpilot.strategies.options_analyzer import OptionsChainAnalyzer
from marketpilot.utils.time_utils import ensure_ist, now_ist


class MultiFactorStrategyEngine:
    """Modular strategy suite combining Trend, Momentum, Breakout, Mean-Reversion, Volatility, and MTF."""

    STRATEGY_NAME = "MTF_CONFLUENCE_V2"

    def __init__(self, config: StrategyConfig, min_risk_reward: float = 2.0) -> None:
        self.config = config
        self.min_risk_reward = min_risk_reward
        self.options_analyzer = OptionsChainAnalyzer()

    @staticmethod
    def _evaluate_sub_strategies(
        last: pd.Series,
        prev: pd.Series,
        mtf: Dict[str, Dict[str, str]],
        breakout_up: bool,
        breakdown_down: bool,
        breakout_desc: str,
        sr_nearest_res: Optional[float],
        sr_nearest_sup: Optional[float],
        atr: float,
    ) -> Dict[str, Any]:
        close = float(last["close"])
        ema9 = float(last["ema_9"])
        ema21 = float(last["ema_21"])
        ema50 = float(last["ema_50"])
        rsi = float(last["rsi"])
        macd_hist = float(last["macd_hist"])
        prev_hist = float(prev["macd_hist"])
        vwap = float(last["vwap"])
        adx = float(last["adx"])
        plus_di = float(last["plus_di"])
        minus_di = float(last["minus_di"])
        vol_ratio = float(last["volume_ratio"])
        bb_pct_b = float(last["bb_pct_b"])
        atr_pct = float(last["atr_pct"])
        bb_width = float(last["bb_width"])

        bull_points = 0.0
        bear_points = 0.0
        bull_factors: List[str] = []
        bear_factors: List[str] = []

        # 1. Trend-Following Strategy (EMA 9/21/50 + ADX/DI) -> max 37 pts
        tf_bull = 0.0
        tf_bear = 0.0
        if ema9 > ema21 > ema50 and close > ema21:
            tf_bull += 22.0
            bull_factors.append(f"[Trend] EMA stack bullish (9:{ema9:.1f} > 21:{ema21:.1f} > 50:{ema50:.1f})")
        elif ema9 > ema21 and close > ema21:
            tf_bull += 14.0
            bull_factors.append(f"[Trend] Short-term EMA bullish (EMA9 {ema9:.1f} > EMA21 {ema21:.1f})")
        elif ema9 < ema21 < ema50 and close < ema21:
            tf_bear += 22.0
            bear_factors.append(f"[Trend] EMA stack bearish (9:{ema9:.1f} < 21:{ema21:.1f} < 50:{ema50:.1f})")
        elif ema9 < ema21 and close < ema21:
            tf_bear += 14.0
            bear_factors.append(f"[Trend] Short-term EMA bearish (EMA9 {ema9:.1f} < EMA21 {ema21:.1f})")

        if adx >= 20.0:
            if plus_di > minus_di:
                tf_bull += 15.0
                bull_factors.append(f"[Trend] ADX={adx:.1f} with +DI ({plus_di:.1f}) > -DI ({minus_di:.1f})")
            elif minus_di > plus_di:
                tf_bear += 15.0
                bear_factors.append(f"[Trend] ADX={adx:.1f} with -DI ({minus_di:.1f}) > +DI ({plus_di:.1f})")
        bull_points += tf_bull
        bear_points += tf_bear

        # 2. Multi-Timeframe Confirmation -> max 18 pts
        mtf_bull_cnt = sum(1 for v in mtf.values() if v["trend"] == MarketTrend.BULLISH.value)
        mtf_bear_cnt = sum(1 for v in mtf.values() if v["trend"] == MarketTrend.BEARISH.value)
        mtf_bull_pts = 0.0
        mtf_bear_pts = 0.0
        if mtf_bull_cnt >= 2:
            mtf_bull_pts = 18.0 if mtf_bull_cnt == len(mtf) else 12.0
            bull_factors.append(f"[MTF] Bullish alignment across {mtf_bull_cnt}/{len(mtf)} timeframes")
        if mtf_bear_cnt >= 2:
            mtf_bear_pts = 18.0 if mtf_bear_cnt == len(mtf) else 12.0
            bear_factors.append(f"[MTF] Bearish alignment across {mtf_bear_cnt}/{len(mtf)} timeframes")
        bull_points += mtf_bull_pts
        bear_points += mtf_bear_pts

        # 3. Momentum Strategy (RSI + MACD + VWAP/Volume) -> max 35 pts
        mom_bull = 0.0
        mom_bear = 0.0
        if 52.0 <= rsi <= 74.0 and macd_hist > 0 and macd_hist >= prev_hist * 0.85:
            mom_bull += 20.0
            bull_factors.append(f"[Momentum] RSI={rsi:.1f}, MACD hist=+{macd_hist:.2f}")
        elif 48.0 <= rsi < 52.0 and macd_hist > prev_hist and macd_hist > 0:
            mom_bull += 12.0
            bull_factors.append(f"[Momentum] Recovering MACD hist (RSI={rsi:.1f})")
        elif 26.0 <= rsi <= 48.0 and macd_hist < 0 and macd_hist <= prev_hist * 0.85:
            mom_bear += 20.0
            bear_factors.append(f"[Momentum] RSI={rsi:.1f}, MACD hist={macd_hist:.2f}")
        elif 48.0 < rsi <= 52.0 and macd_hist < prev_hist and macd_hist < 0:
            mom_bear += 12.0
            bear_factors.append(f"[Momentum] Weakening MACD hist (RSI={rsi:.1f})")

        if close > vwap and vol_ratio >= 0.9:
            mom_bull += 15.0 if vol_ratio >= 1.15 else 10.0
            bull_factors.append(f"[VWAP/Vol] Above VWAP ({vwap:.2f}), vol {vol_ratio:.2f}x")
        elif close < vwap and vol_ratio >= 0.9:
            mom_bear += 15.0 if vol_ratio >= 1.15 else 10.0
            bear_factors.append(f"[VWAP/Vol] Below VWAP ({vwap:.2f}), vol {vol_ratio:.2f}x")
        bull_points += mom_bull
        bear_points += mom_bear

        # 4. Breakout Strategy (S/R + Bollinger expansion) -> max 10 pts
        bo_bull = 0.0
        bo_bear = 0.0
        if breakout_up:
            bo_bull += 10.0
            bull_factors.append(f"[Breakout] {breakout_desc}")
        elif 0.52 <= bb_pct_b <= 0.95 and (sr_nearest_res is None or sr_nearest_res > close + atr * 0.5):
            bo_bull += 7.0
            bull_factors.append(f"[Structure] BB %B={bb_pct_b:.2f} with headroom to resistance")

        if breakdown_down:
            bo_bear += 10.0
            bear_factors.append(f"[Breakout] {breakout_desc}")
        elif 0.05 <= bb_pct_b <= 0.48 and (sr_nearest_sup is None or sr_nearest_sup < close - atr * 0.5):
            bo_bear += 7.0
            bear_factors.append(f"[Structure] BB %B={bb_pct_b:.2f} with room to support")
        bull_points += bo_bull
        bear_points += bo_bear

        # 5. Mean-Reversion Research Observation (non-actionable context in sideways regimes)
        mr_note = "NEUTRAL"
        if adx < 20.0:
            if rsi < 33.0 and bb_pct_b < 0.15:
                mr_note = f"OVERSOLD_BOUNCE_RESEARCH (RSI {rsi:.1f}, %B {bb_pct_b:.2f} in low-ADX range)"
            elif rsi > 67.0 and bb_pct_b > 0.85:
                mr_note = f"OVERBOUGHT_FADE_RESEARCH (RSI {rsi:.1f}, %B {bb_pct_b:.2f} in low-ADX range)"

        # 6. Volatility Regime Summary
        vol_regime = (
            "HIGH_VOLATILITY"
            if atr_pct >= 1.5 or bb_width >= 3.5
            else ("LOW_VOLATILITY" if atr_pct <= 0.45 else "NORMAL_VOLATILITY")
        )

        sub_scores = {
            "trend_following": {"bull": tf_bull, "bear": tf_bear},
            "momentum_vwap": {"bull": mom_bull, "bear": mom_bear},
            "breakout_structure": {"bull": bo_bull, "bear": bo_bear},
            "mtf_confirmation": {"bull": mtf_bull_pts, "bear": mtf_bear_pts},
            "mean_reversion_research": mr_note,
            "volatility_regime": vol_regime,
        }

        return {
            "bull_points": bull_points,
            "bear_points": bear_points,
            "bull_factors": bull_factors,
            "bear_factors": bear_factors,
            "sub_scores": sub_scores,
        }

    def evaluate(
        self,
        instrument_spec: InstrumentSpec,
        frames: Dict[str, pd.DataFrame],
        option_chain: Optional[List[OptionContract]] = None,
        data_source: str = "DemoMarketData",
        data_status: DataStatus = DataStatus.DEMO_DATA,
        paper_trading_permitted: bool = True,
        is_simulated: bool = True,
        ml_regime: Optional[str] = None,
        ml_quality_score: Optional[float] = None,
        as_of: Optional[datetime] = None,
    ) -> TradeSignal:
        primary_tf = self.config.primary_timeframe
        df_primary = frames.get(primary_tf)
        if df_primary is None or df_primary.empty:
            for tf in self.config.timeframes:
                if tf in frames and not frames[tf].empty:
                    primary_tf = tf
                    df_primary = frames[tf]
                    break

        ts_now = ensure_ist(as_of) if as_of else now_ist()
        if data_status in {DataStatus.DATA_UNAVAILABLE, DataStatus.ACCESS_RESTRICTED}:
            return self._no_trade(
                instrument_spec,
                ts_now,
                primary_tf,
                data_source,
                data_status,
                paper_trading_permitted,
                is_simulated,
                [f"Signals halted: source '{data_source}' status is {data_status.value}."],
                MarketTrend.UNKNOWN,
            )

        if df_primary is None or len(df_primary) < 55:
            return self._no_trade(
                instrument_spec,
                ts_now,
                primary_tf,
                data_source,
                data_status,
                paper_trading_permitted,
                is_simulated,
                ["Insufficient candle history (< 55 bars) for multi-indicator confluence."],
                MarketTrend.UNKNOWN,
            )

        df_ind = compute_indicators(df_primary, self.config)
        last = df_ind.iloc[-1]
        prev = df_ind.iloc[-2]
        bar_ts = ensure_ist(last["timestamp"].to_pydatetime()) if "timestamp" in df_ind.columns else ts_now

        sr = detect_support_resistance(df_ind, lookback=self.config.sr_lookback_bars)
        breakout = detect_breakout_breakdown(df_ind, sr)
        mtf = compute_multi_timeframe_context(frames, self.config)
        trend, trend_detail = classify_timeframe_trend(df_ind)

        close = float(last["close"])
        atr = max(float(last["atr"]), close * 0.0015)
        rsi = float(last["rsi"])
        ema9 = float(last["ema_9"])
        ema21 = float(last["ema_21"])
        vwap = float(last["vwap"])

        readings = {
            "close": round(close, 2),
            "ema_9": round(ema9, 2),
            "ema_21": round(ema21, 2),
            "ema_50": round(float(last["ema_50"]), 2),
            "rsi": round(rsi, 2),
            "macd": round(float(last["macd"]), 2),
            "macd_signal": round(float(last["macd_signal"]), 2),
            "macd_hist": round(float(last["macd_hist"]), 2),
            "vwap": round(vwap, 2),
            "atr": round(atr, 2),
            "adx": round(float(last["adx"]), 2),
            "volume_ratio": round(float(last["volume_ratio"]), 2),
            "nearest_support": sr.nearest_support,
            "nearest_resistance": sr.nearest_resistance,
            "mtf": mtf,
        }

        eval_out = self._evaluate_sub_strategies(
            last=last,
            prev=prev,
            mtf=mtf,
            breakout_up=breakout.breakout_up,
            breakdown_down=breakout.breakdown_down,
            breakout_desc=breakout.description,
            sr_nearest_res=sr.nearest_resistance,
            sr_nearest_sup=sr.nearest_support,
            atr=atr,
        )
        bull_points = eval_out["bull_points"]
        bear_points = eval_out["bear_points"]
        bull_factors = eval_out["bull_factors"]
        bear_factors = eval_out["bear_factors"]
        sub_scores = eval_out["sub_scores"]

        bull_net = bull_points - bear_points * 0.35
        bear_net = bear_points - bull_points * 0.35

        if bull_net >= bear_net:
            bias = "BULL"
            confidence = round(max(0.0, min(100.0, bull_points - bear_points * 0.25)), 1)
            factors = bull_factors
        else:
            bias = "BEAR"
            confidence = round(max(0.0, min(100.0, bear_points - bull_points * 0.25)), 1)
            factors = bear_factors

        if (
            len(factors) < self.config.min_confirming_factors
            or confidence < self.config.min_signal_confidence
            or (rsi > 78.0 and bias == "BULL")
            or (rsi < 22.0 and bias == "BEAR")
        ):
            reasons = list(factors) if factors else [trend_detail]
            if len(factors) < self.config.min_confirming_factors:
                reasons.append(
                    f"Blocked single-indicator trigger: only {len(factors)} factor(s) confirmed "
                    f"(minimum {self.config.min_confirming_factors} required)."
                )
            if confidence < self.config.min_signal_confidence:
                reasons.append(
                    f"Confidence {confidence:.1f} below threshold {self.config.min_signal_confidence:.1f}."
                )
            if rsi > 78.0 and bias == "BULL":
                reasons.append(f"RSI overbought ({rsi:.1f} > 78); avoiding chasing.")
            if rsi < 22.0 and bias == "BEAR":
                reasons.append(f"RSI oversold ({rsi:.1f} < 22); avoiding chasing.")
            return self._no_trade(
                instrument_spec,
                bar_ts,
                primary_tf,
                data_source,
                data_status,
                paper_trading_permitted,
                is_simulated,
                reasons,
                trend,
                confidence=confidence,
                ml_regime=ml_regime,
                ml_quality_score=ml_quality_score,
                indicator_readings=readings,
                sub_scores=sub_scores,
            )

        is_options = instrument_spec.instrument_type == "INDEX_OPTIONS"
        if is_options:
            direction = Direction.CALL if bias == "BULL" else Direction.PUT
        else:
            direction = Direction.LONG if bias == "BULL" else Direction.SHORT

        sl_dist = max(atr * 1.4, close * 0.002)
        if bias == "BULL":
            entry_low = round(close - atr * 0.25, 2)
            entry_high = round(close + atr * 0.15, 2)
            stop_loss = round(close - sl_dist, 2)
            if sr.nearest_support and (close - sr.nearest_support) <= atr * 2.2:
                stop_loss = round(min(stop_loss, sr.nearest_support - atr * 0.2), 2)
            risk_dist = max(0.5, close - stop_loss)
            target_1 = round(close + risk_dist * self.min_risk_reward, 2)
            target_2 = round(close + risk_dist * (self.min_risk_reward + 1.0), 2)
            invalidations = [
                f"15m candle close below SL {stop_loss:.2f}",
                f"EMA9 ({ema9:.2f}) crosses below EMA21 ({ema21:.2f})",
                f"Loss of VWAP ({vwap:.2f}) with expanding sell volume",
            ]
        else:
            entry_low = round(close - atr * 0.15, 2)
            entry_high = round(close + atr * 0.25, 2)
            stop_loss = round(close + sl_dist, 2)
            if sr.nearest_resistance and (sr.nearest_resistance - close) <= atr * 2.2:
                stop_loss = round(max(stop_loss, sr.nearest_resistance + atr * 0.2), 2)
            risk_dist = max(0.5, stop_loss - close)
            target_1 = round(close - risk_dist * self.min_risk_reward, 2)
            target_2 = round(close - risk_dist * (self.min_risk_reward + 1.0), 2)
            invalidations = [
                f"15m candle close above SL {stop_loss:.2f}",
                f"EMA9 ({ema9:.2f}) crosses above EMA21 ({ema21:.2f})",
                f"Reclaim above VWAP ({vwap:.2f}) with expanding buy volume",
            ]

        rr_ratio = round(abs(target_1 - close) / max(1e-6, abs(close - stop_loss)), 2)

        option_idea = None
        if is_options and option_chain:
            option_idea = self.options_analyzer.select_option_idea(
                contracts=option_chain,
                direction=direction,
                spot_price=close,
                underlying_atr=atr,
                min_rr=self.min_risk_reward,
            )
            if option_idea is None and data_status == DataStatus.DEMO_DATA:
                return self._no_trade(
                    instrument_spec,
                    bar_ts,
                    primary_tf,
                    data_source,
                    data_status,
                    paper_trading_permitted,
                    is_simulated,
                    factors + ["No liquid option contract passed spread/OI/premium filters."],
                    trend,
                    confidence=confidence,
                    ml_regime=ml_regime,
                    ml_quality_score=ml_quality_score,
                    indicator_readings=readings,
                    sub_scores=sub_scores,
                )

        if instrument_spec.symbol == "BTCINR" and direction == Direction.SHORT:
            factors.append(
                "Note: CoinDCX spot supports spot buys only; SHORT is tracked for research/paper simulation only."
            )

        mode_label = (
            "PAPER / SIMULATED"
            if paper_trading_permitted
            else "ANALYSIS ONLY (NO PAPER BROKER)"
        )

        # In analysis-only live observations where entry/SL execution is not authorized, keep levels informational
        return TradeSignal(
            signal_id=f"SIG-{instrument_spec.symbol}-{uuid.uuid4().hex[:8].upper()}",
            instrument=instrument_spec.symbol,
            direction=direction,
            entry_low=entry_low,
            entry_high=entry_high,
            entry_price=round(close, 2),
            stop_loss=stop_loss,
            target_1=target_1,
            target_2=target_2,
            risk_reward_ratio=rr_ratio,
            confidence_score=confidence,
            strategy_name=self.STRATEGY_NAME,
            strategy_reasons=factors,
            market_trend=trend,
            signal_timestamp=bar_ts,
            invalidation_conditions=invalidations,
            timeframe=primary_tf,
            data_source=data_source,
            data_status=data_status,
            paper_trading_permitted=paper_trading_permitted,
            mode_label=mode_label,
            is_simulated=is_simulated,
            ml_regime=ml_regime,
            ml_quality_score=ml_quality_score,
            option_idea=option_idea,
            indicator_readings=readings,
            sub_strategy_scores=sub_scores,
            metadata=readings,
        )

    def _no_trade(
        self,
        spec: InstrumentSpec,
        ts: datetime,
        timeframe: str,
        data_source: str,
        data_status: DataStatus,
        paper_trading_permitted: bool,
        is_simulated: bool,
        reasons: List[str],
        trend: MarketTrend,
        confidence: float = 0.0,
        ml_regime: Optional[str] = None,
        ml_quality_score: Optional[float] = None,
        indicator_readings: Optional[Dict[str, Any]] = None,
        sub_scores: Optional[Dict[str, Any]] = None,
    ) -> TradeSignal:
        mode_label = (
            "PAPER / SIMULATED"
            if paper_trading_permitted
            else "ANALYSIS ONLY (NO PAPER BROKER)"
        )
        return TradeSignal(
            signal_id=f"SIG-{spec.symbol}-{uuid.uuid4().hex[:8].upper()}",
            instrument=spec.symbol,
            direction=Direction.NO_TRADE,
            entry_low=None,
            entry_high=None,
            entry_price=None,
            stop_loss=None,
            target_1=None,
            target_2=None,
            risk_reward_ratio=0.0,
            confidence_score=confidence,
            strategy_name=self.STRATEGY_NAME,
            strategy_reasons=reasons,
            market_trend=trend,
            signal_timestamp=ensure_ist(ts),
            invalidation_conditions=["No active trade setup."],
            timeframe=timeframe,
            data_source=data_source,
            data_status=data_status,
            paper_trading_permitted=paper_trading_permitted,
            mode_label=mode_label,
            is_simulated=is_simulated,
            ml_regime=ml_regime,
            ml_quality_score=ml_quality_score,
            indicator_readings=indicator_readings or {},
            sub_strategy_scores=sub_scores or {},
        )
