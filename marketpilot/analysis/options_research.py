"""Indian Index Options Research Module (NIFTY 50 & SENSEX).

Strict honesty and compliance safeguards:
- Evaluates expiry dates, strikes, CALL/PUT premiums, OI, OI change, volume,
  IV, Greeks (Delta, Gamma, Theta, Vega), Put-Call Ratio, and chain structure.
- Never invents option premiums or Greeks when live data omits them.
- Distinguishes indicative simulated data from live personal-analysis quotes.
- Shows DATA UNAVAILABLE / ACCESS RESTRICTED when authorized options data is absent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from marketpilot.models import DataStatus, OptionContract


@dataclass
class OptionsResearchReport:
    instrument: str
    status: DataStatus
    data_source: str
    is_indicative_only: bool
    executable_contract_info: bool
    spot_price: Optional[float]
    expiries: List[str]
    contract_count: int
    lot_size: Optional[int]
    pcr_oi: Optional[float]
    pcr_volume: Optional[float]
    max_ce_oi_strike: Optional[float]
    max_pe_oi_strike: Optional[float]
    estimated_max_pain: Optional[float]
    atm_strike: Optional[float]
    greeks_available: bool
    iv_available: bool
    contracts: List[OptionContract] = field(default_factory=list)
    observations: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)


class IndianOptionsResearcher:
    """Analyzes NIFTY 50 and SENSEX option chains without fabricating missing data."""

    def analyze_chain(
        self,
        instrument: str,
        contracts: List[OptionContract],
        spot_price: Optional[float],
        data_source: str,
        data_status: DataStatus,
    ) -> OptionsResearchReport:
        if data_status in {DataStatus.ACCESS_RESTRICTED, DataStatus.DATA_UNAVAILABLE} or not contracts:
            reason = (
                "Access restricted by data provider terms/credentials."
                if data_status == DataStatus.ACCESS_RESTRICTED
                else "Authorized option-chain data unavailable (not fabricated)."
            )
            return OptionsResearchReport(
                instrument=instrument,
                status=(
                    DataStatus.ACCESS_RESTRICTED
                    if data_status == DataStatus.ACCESS_RESTRICTED
                    else DataStatus.DATA_UNAVAILABLE
                ),
                data_source=data_source,
                is_indicative_only=True,
                executable_contract_info=False,
                spot_price=spot_price,
                expiries=[],
                contract_count=0,
                lot_size=None,
                pcr_oi=None,
                pcr_volume=None,
                max_ce_oi_strike=None,
                max_pe_oi_strike=None,
                estimated_max_pain=None,
                atm_strike=None,
                greeks_available=False,
                iv_available=False,
                contracts=[],
                observations=[],
                limitations=[reason],
            )

        expiries = sorted({c.expiry for c in contracts})
        lot_size = contracts[0].lot_size if contracts else None
        ce_list = [c for c in contracts if c.option_type == "CE"]
        pe_list = [c for c in contracts if c.option_type == "PE"]

        ce_oi_total = sum(c.oi for c in ce_list if c.oi is not None)
        pe_oi_total = sum(c.oi for c in pe_list if c.oi is not None)
        pcr_oi = round(pe_oi_total / ce_oi_total, 3) if ce_oi_total > 0 else None

        ce_vol_total = sum(c.volume for c in ce_list if c.volume is not None)
        pe_vol_total = sum(c.volume for c in pe_list if c.volume is not None)
        pcr_vol = round(pe_vol_total / ce_vol_total, 3) if ce_vol_total > 0 else None

        max_ce_strike = (
            max((c for c in ce_list if c.oi is not None), key=lambda x: x.oi or 0).strike
            if any(c.oi is not None for c in ce_list)
            else None
        )
        max_pe_strike = (
            max((c for c in pe_list if c.oi is not None), key=lambda x: x.oi or 0).strike
            if any(c.oi is not None for c in pe_list)
            else None
        )

        # Max Pain calculation where OI exists
        strikes = sorted({c.strike for c in contracts})
        max_pain = None
        if strikes and any(c.oi for c in contracts):
            pain_by_strike: Dict[float, float] = {}
            for exp_spot in strikes:
                pain = 0.0
                for c in contracts:
                    oi = float(c.oi or 0)
                    if c.option_type == "CE":
                        pain += max(0.0, exp_spot - c.strike) * oi
                    else:
                        pain += max(0.0, c.strike - exp_spot) * oi
                pain_by_strike[exp_spot] = pain
            max_pain = min(pain_by_strike, key=pain_by_strike.get)

        atm_strike = (
            min(strikes, key=lambda s: abs(s - spot_price))
            if strikes and spot_price
            else None
        )
        greeks_available = any(c.delta is not None or c.theta is not None for c in contracts)
        iv_available = any(c.iv is not None for c in contracts)
        is_sim = any(c.is_simulated for c in contracts)

        observations: List[str] = []
        if pcr_oi is not None:
            bias_txt = (
                "bullish/supportive put writing"
                if pcr_oi >= 1.1
                else ("bearish/heavy call writing" if pcr_oi <= 0.8 else "balanced positioning")
            )
            observations.append(f"Put-Call Ratio (OI): {pcr_oi:.3f} ({bias_txt}).")
        if max_ce_strike is not None and max_pe_strike is not None:
            observations.append(
                f"OI Structure: Resistance cluster at {max_ce_strike:,.0f} CE | Support cluster at {max_pe_strike:,.0f} PE."
            )
        if max_pain is not None:
            observations.append(f"Estimated Max Pain strike: {max_pain:,.0f}.")

        limitations: List[str] = []
        if is_sim:
            limitations.append(
                "INDICATIVE DEMO DATA ONLY: Option premiums, OI, IV, and Greeks are synthetic; not live executable quotes."
            )
        else:
            limitations.append(
                "PERSONAL ANALYSIS QUOTES ONLY: Contract specs & LTP/OI come from Kite /quote; "
                "live IV/Greeks/OI-change are omitted unless provided by an authorized calculation source."
            )

        return OptionsResearchReport(
            instrument=instrument,
            status=data_status,
            data_source=data_source,
            is_indicative_only=is_sim,
            executable_contract_info=not is_sim,
            spot_price=spot_price,
            expiries=expiries,
            contract_count=len(contracts),
            lot_size=lot_size,
            pcr_oi=pcr_oi,
            pcr_volume=pcr_vol,
            max_ce_oi_strike=max_ce_strike,
            max_pe_oi_strike=max_pe_strike,
            estimated_max_pain=max_pain,
            atm_strike=atm_strike,
            greeks_available=greeks_available,
            iv_available=iv_available,
            contracts=contracts,
            observations=observations,
            limitations=limitations,
        )
