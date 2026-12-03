"""Options-chain analysis for NIFTY 50 (NFO) and SENSEX (BFO) CALL/PUT ideas."""

from __future__ import annotations

from typing import List, Optional

from marketpilot.models import Direction, OptionContract, OptionIdea


class OptionsChainAnalyzer:
    """Evaluates option-chain liquidity, spread, moneyness, and premium R:R safely."""

    def __init__(
        self,
        max_spread_pct: float = 3.5,
        min_oi: int = 10000,
        min_volume: int = 1000,
        min_premium: float = 20.0,
    ) -> None:
        self.max_spread_pct = max_spread_pct
        self.min_oi = min_oi
        self.min_volume = min_volume
        self.min_premium = min_premium

    def select_option_idea(
        self,
        contracts: List[OptionContract],
        direction: Direction,
        spot_price: float,
        underlying_atr: float,
        min_rr: float = 2.0,
    ) -> Optional[OptionIdea]:
        if direction not in {Direction.CALL, Direction.PUT} or not contracts:
            return None

        target_type = "CE" if direction == Direction.CALL else "PE"
        candidates = [
            c
            for c in contracts
            if c.option_type == target_type
            and c.ltp is not None
            and c.ltp >= self.min_premium
            and (c.oi or 0) >= self.min_oi
            and (c.volume or 0) >= self.min_volume
            and c.spread_pct <= self.max_spread_pct
        ]
        if not candidates:
            candidates = [
                c
                for c in contracts
                if c.option_type == target_type
                and c.ltp is not None
                and c.ltp >= self.min_premium
                and c.spread_pct <= 5.0
            ]
        if not candidates:
            return None

        def _score_contract(c: OptionContract) -> float:
            dist_pct = abs(c.strike - spot_price) / max(1.0, spot_price) * 100.0
            is_atm_or_slight_itm = (
                (target_type == "CE" and c.strike <= spot_price * 1.003)
                or (target_type == "PE" and c.strike >= spot_price * 0.997)
            )
            liquidity_bonus = min(30.0, ((c.oi or 0) / 1_000_000.0) * 10.0)
            spread_penalty = c.spread_pct * 5.0
            return (15.0 if is_atm_or_slight_itm else 0.0) + liquidity_bonus - dist_pct * 12.0 - spread_penalty

        best = max(candidates, key=_score_contract)
        ltp = float(best.ltp or 0.0)
        eff_delta = abs(best.delta) if best.delta is not None and best.delta != 0 else 0.45
        expected_opt_move = max(ltp * 0.14, underlying_atr * eff_delta * 1.3)
        sl_dist = round(max(ltp * 0.22, expected_opt_move * 0.65), 2)
        sl_dist = min(sl_dist, round(ltp * 0.40, 2))
        sl_dist = max(sl_dist, 4.0)

        entry_low = round(max(1.0, ltp * 0.985), 2)
        entry_high = round(ltp * 1.015, 2)
        stop_loss = round(max(1.0, ltp - sl_dist), 2)
        actual_risk = max(1.0, ltp - stop_loss)
        target_1 = round(ltp + actual_risk * min_rr, 2)
        target_2 = round(ltp + actual_risk * (min_rr + 1.0), 2)

        rationale = [
            f"Selected {best.tradingsymbol} (Expiry {best.expiry}, Strike {best.strike:.0f} {best.option_type}).",
            f"Liquidity check: OI={best.oi:,} | Vol={best.volume:,} | Spread={best.spread_pct:.2f}%."
            if best.oi is not None and best.volume is not None
            else f"Spread={best.spread_pct:.2f}% (OI/Vol partially unavailable).",
            f"Reference setup: LTP ₹{ltp:.2f}, SL ₹{stop_loss:.2f}, T1 ₹{target_1:.2f} (1:{min_rr:.1f} R:R).",
        ]
        warnings = []
        if best.is_simulated:
            warnings.append("Option chain pricing & Greeks are SIMULATED demo estimates.")
        else:
            warnings.append("Live personal analysis observation only (not executable through PaperBroker).")
        warnings.append("Long options face continuous theta decay; never hold past invalidation.")

        return OptionIdea(
            contract=best,
            action=direction.value,
            entry_low=entry_low,
            entry_high=entry_high,
            stop_loss_premium=stop_loss,
            target_1_premium=target_1,
            target_2_premium=target_2,
            rationale=rationale,
            warnings=warnings,
        )
