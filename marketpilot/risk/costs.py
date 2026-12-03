"""Transaction cost, brokerage, tax, and slippage estimators."""

from __future__ import annotations

from marketpilot.models import CostBreakdown, InstrumentSpec


def estimate_side_cost(
    spec: InstrumentSpec,
    price: float,
    quantity: float,
    side: str,  # "BUY" or "SELL"
) -> CostBreakdown:
    """Estimate realistic single-side brokerage, statutory taxes, fees, and slippage in INR."""
    turnover = max(0.0, float(price) * float(quantity))
    c = spec.costs
    side_u = side.upper()

    if spec.instrument_type == "CRYPTO_SPOT":
        fee = turnover * c.maker_taker_fee_pct
        gst = fee * c.gst_on_fee_pct
        tds = turnover * c.tds_sell_pct if side_u == "SELL" else 0.0
        slippage = turnover * (c.slippage_bps / 10000.0)
        return CostBreakdown(
            brokerage=round(fee, 4),
            exchange_charges=0.0,
            taxes_and_duties=0.0,
            gst=round(gst, 4),
            slippage_estimate=round(slippage, 4),
            tds_note=round(tds, 4),
        )

    brokerage = c.brokerage_per_order_inr if turnover > 0 else 0.0
    exchange_chg = turnover * c.exchange_txn_pct
    sebi_chg = turnover * c.sebi_turnover_pct
    stt_or_ctt = 0.0
    if side_u == "SELL":
        stt_or_ctt = turnover * (c.stt_sell_pct + c.ctt_sell_pct)
    stamp = turnover * c.stamp_duty_buy_pct if side_u == "BUY" else 0.0
    gst = (brokerage + exchange_chg + sebi_chg) * c.gst_pct
    slippage = turnover * (c.slippage_bps / 10000.0)

    return CostBreakdown(
        brokerage=round(brokerage, 4),
        exchange_charges=round(exchange_chg + sebi_chg, 4),
        taxes_and_duties=round(stt_or_ctt + stamp, 4),
        gst=round(gst, 4),
        slippage_estimate=round(slippage, 4),
        tds_note=0.0,
    )


def estimate_round_trip_cost(
    spec: InstrumentSpec,
    entry_price: float,
    exit_price: float,
    quantity: float,
) -> float:
    """Total estimated round-trip brokerage, taxes, fees, and slippage in INR."""
    buy_cost = estimate_side_cost(spec, entry_price, quantity, "BUY")
    sell_cost = estimate_side_cost(spec, exit_price, quantity, "SELL")
    return round(buy_cost.total_cost + sell_cost.total_cost, 4)
