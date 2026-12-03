"""MarketPilot AI — Responsive 14-Section Research & Paper-Trading Streamlit Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from marketpilot.analysis.reports import AnalysisReport
from marketpilot.app import MarketPilotApp
from marketpilot.data.demo_data import export_demo_samples
from marketpilot.indicators.technical import compute_indicators, detect_support_resistance
from marketpilot.models import DataStatus
from marketpilot.reporting.metrics import (
    compute_performance_summary,
    daily_performance_report,
    strategy_breakdown,
)
from marketpilot.utils.time_utils import now_ist

st.set_page_config(
    page_title="MarketPilot AI | Analysis & Paper Trading",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

SECTIONS = [
    "1. Market Overview",
    "2. NIFTY 50 Analysis",
    "3. SENSEX Analysis",
    "4. Indian Options Research",
    "5. MCX Crude Oil",
    "6. Bitcoin",
    "7. AI Market Intelligence",
    "8. Historical Backtesting",
    "9. Paper Trading",
    "10. Portfolio Analytics",
    "11. Telegram Alerts",
    "12. Data Source Status",
    "13. Risk Monitor",
    "14. System Health",
]


@st.cache_resource
def get_app() -> MarketPilotApp:
    app = MarketPilotApp()
    samples_dir = app.config.historical_csv_dir
    if not samples_dir.exists() or not any(samples_dir.glob("*.csv")):
        export_demo_samples(samples_dir)
    return app


@st.cache_data(ttl=120, show_spinner="Loading market analysis...")
def _cached_analysis_cycle(analysis_mode: str) -> dict:
    return get_app().run_personal_analysis_cycle(
        analysis_mode=analysis_mode, notify=False
    )


@st.cache_data(ttl=120, show_spinner="Loading paper trading dataset...")
def _cached_paper_preview(paper_mode: str) -> dict:
    return get_app().run_paper_trading_cycle(
        paper_mode=paper_mode, execute_paper=False, notify=False
    )


def _status_badge(status: DataStatus, source: str) -> None:
    if status == DataStatus.LIVE_DATA:
        st.success(f"Source Status: **LIVE DATA** (`{source}`) — Analysis Only (Disconnected from PaperBroker)")
    elif status == DataStatus.DEMO_DATA:
        st.info(f"Source Status: **DEMO DATA** (`{source}`) — Synthetic / Simulated Only (Not Live Prices)")
    elif status == DataStatus.HISTORICAL_DATA:
        st.info(f"Source Status: **HISTORICAL DATA** (`{source}`) — CSV Historical Dataset")
    elif status == DataStatus.ACCESS_RESTRICTED:
        st.warning(f"Source Status: **ACCESS RESTRICTED** (`{source}`) — Restricted by Provider Terms / Credentials")
    else:
        st.error(f"Source Status: **DATA UNAVAILABLE** (`{source}`) — Signals Halted")


def _build_indicator_chart(df: pd.DataFrame, title: str) -> go.Figure:
    ind = compute_indicators(df)
    sr = detect_support_resistance(ind)
    tail = ind.tail(120)

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.52, 0.16, 0.16, 0.16],
        subplot_titles=(title, "Volume", "RSI (14)", "MACD (12,26,9)"),
    )
    fig.add_trace(
        go.Candlestick(
            x=tail["timestamp"],
            open=tail["open"],
            high=tail["high"],
            low=tail["low"],
            close=tail["close"],
            name="Price",
        ),
        row=1,
        col=1,
    )
    for col_name, color, label in [
        ("ema_9", "#2E86DE", "EMA 9"),
        ("ema_21", "#F39C12", "EMA 21"),
        ("ema_50", "#8E44AD", "EMA 50"),
        ("vwap", "#16A085", "VWAP"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=tail["timestamp"],
                y=tail[col_name],
                mode="lines",
                line=dict(width=1.4, color=color),
                name=label,
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=tail["timestamp"],
            y=tail["bb_upper"],
            mode="lines",
            line=dict(width=1, dash="dot", color="rgba(150,150,150,0.6)"),
            name="BB Upper",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=tail["timestamp"],
            y=tail["bb_lower"],
            mode="lines",
            line=dict(width=1, dash="dot", color="rgba(150,150,150,0.6)"),
            name="BB Lower",
        ),
        row=1,
        col=1,
    )
    if sr.nearest_support:
        fig.add_hline(
            y=sr.nearest_support,
            line_dash="dash",
            line_color="#27AE60",
            annotation_text=f"Support {sr.nearest_support:,.2f}",
            row=1,
            col=1,
        )
    if sr.nearest_resistance:
        fig.add_hline(
            y=sr.nearest_resistance,
            line_dash="dash",
            line_color="#E74C3C",
            annotation_text=f"Resistance {sr.nearest_resistance:,.2f}",
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Bar(x=tail["timestamp"], y=tail["volume"], name="Volume", marker_color="#5D6D7E"),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=tail["timestamp"], y=tail["rsi"], name="RSI", line=dict(color="#2980B9")),
        row=3,
        col=1,
    )
    fig.add_hline(y=70, line_dash="dot", line_color="#E74C3C", row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#27AE60", row=3, col=1)
    fig.add_trace(
        go.Bar(x=tail["timestamp"], y=tail["macd_hist"], name="MACD Hist", marker_color="#7F8C8D"),
        row=4,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=tail["timestamp"], y=tail["macd"], name="MACD", line=dict(color="#2E86DE")),
        row=4,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=tail["timestamp"], y=tail["macd_signal"], name="Signal", line=dict(color="#E67E22")
        ),
        row=4,
        col=1,
    )
    fig.update_layout(
        height=680,
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    return fig


def _render_analysis_panel(
    app: MarketPilotApp,
    inst: str,
    analysis_out: dict,
    tf: str,
) -> None:
    rep: AnalysisReport = analysis_out["reports"][inst]
    bundle = analysis_out["bundles"][inst]
    sig = analysis_out["signals"][inst]

    _status_badge(rep.display_status, rep.data_source)
    if rep.latest_timestamp:
        st.caption(f"Latest Data Timestamp: `{rep.latest_timestamp.strftime('%Y-%m-%d %H:%M:%S IST')}` | Quality: `{rep.data_quality}` | Linked to PaperBroker: `False`")

    if rep.indicator_readings:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Spot / Close", f"₹{rep.indicator_readings['close']:,.2f}")
        c2.metric("Trend", rep.market_trend.value)
        c3.metric("RSI (14)", f"{rep.indicator_readings['rsi_14']:.2f}")
        c4.metric("ADX (14)", f"{rep.indicator_readings['adx_14']:.2f}")

        st.markdown(f"**Momentum:** `{rep.momentum}` | **Volatility:** `{rep.volatility}`")
        col_obs1, col_obs2 = st.columns(2)
        with col_obs1:
            st.markdown("**Bullish Observations**")
            for item in rep.bullish_observations or ["None"]:
                st.markdown(f"- {item}")
            st.markdown(f"**Support Levels:** `{rep.support_levels}`")
        with col_obs2:
            st.markdown("**Bearish Observations**")
            for item in rep.bearish_observations or ["None"]:
                st.markdown(f"- {item}")
            st.markdown(f"**Resistance Levels:** `{rep.resistance_levels}`")

        df_tf = bundle.frames.get(tf)
        if df_tf is not None and not df_tf.empty:
            st.plotly_chart(
                _build_indicator_chart(
                    df_tf,
                    f"{rep.display_name} ({tf}) — {rep.display_status.value} [{rep.data_source}]",
                ),
                width="stretch",
            )

        with st.expander("Full Indicator Readings & Multi-Timeframe Context"):
            st.json({"indicators": rep.indicator_readings, "mtf": rep.multi_timeframe})

        with st.expander("Analysis-Only Strategy Observation (Non-Broker)"):
            st.caption(
                f"Mode: `{sig.mode_label}` | Direction: `{sig.direction.value}` | "
                f"Heuristic Score: `{sig.confidence_score:.1f}/100` (not probability of profit)"
            )
            st.write(sig.strategy_reasons)
    else:
        st.warning("Indicator readings unavailable because feed data is missing, stale, or access restricted.")

    if rep.analysis_limitations:
        with st.expander("Data Permissions & Analysis Limitations"):
            for lim in rep.analysis_limitations:
                st.markdown(f"- {lim}")


def main() -> None:
    app = get_app()

    st.markdown(
        """
        <div style="background-color:#111827;border-left:6px solid #f59e0b;padding:12px 16px;border-radius:6px;margin-bottom:12px;">
            <strong style="color:#fbbf24;font-size:15px;">STRICT COMPLIANCE & SAFETY SEPARATION</strong>
            <span style="color:#e5e7eb;"> — Live broker execution is permanently disabled.
            <b>Path A (Personal Analysis)</b> never calls PaperBroker. <b>Path B (Paper Trading)</b> runs strictly on
            <code>DEMO DATA</code> or authorized <code>HISTORICAL DATA</code> CSVs.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.title("MarketPilot AI — Multi-Market Research & Paper Trading")

    with st.sidebar:
        st.header("Navigation (14 Modules)")
        active_section = st.radio("Select Section", SECTIONS, index=0)

        st.divider()
        st.subheader("Path A: Analysis Data Source")
        analysis_mode = st.selectbox(
            "Analysis Feed Mode",
            options=["DEMO", "HISTORICAL_CSV", "USER_CSV", "LIVE_ANALYSIS"],
            index=["DEMO", "HISTORICAL_CSV", "USER_CSV", "LIVE_ANALYSIS"].index(
                app.config.analysis_data_mode
            ),
            help="LIVE_ANALYSIS uses read-only personal Zerodha/MCX/CoinDCX feeds and NEVER connects to PaperBroker.",
        )

        st.subheader("Path B: Paper Trading Source")
        paper_mode = st.selectbox(
            "Paper Simulation Dataset",
            options=["DEMO", "HISTORICAL_CSV", "USER_CSV"],
            index=["DEMO", "HISTORICAL_CSV", "USER_CSV"].index(app.config.paper_data_mode),
            help="Zerodha & live feeds are strictly prohibited from PaperBroker.",
        )

        tf_choice = st.selectbox("Chart Timeframe", options=app.config.strategy.timeframes, index=1)

        if st.button("Refresh Analysis (Path A)", width="stretch"):
            _cached_analysis_cycle.clear()
            st.session_state["analysis_out"] = app.run_personal_analysis_cycle(
                analysis_mode=analysis_mode, notify=False
            )
        if st.button("Run Paper Cycle (Path B)", type="primary", width="stretch"):
            _cached_paper_preview.clear()
            st.session_state["paper_out"] = app.run_paper_trading_cycle(
                paper_mode=paper_mode, execute_paper=True, notify=False
            )

        st.divider()
        st.subheader("Emergency Controls")
        if app.paper_broker.is_emergency_stop_active():
            st.error("EMERGENCY STOP: ACTIVE")
            if st.button("Clear Emergency Stop", width="stretch"):
                app.paper_broker.clear_emergency_stop()
                st.rerun()
        else:
            if st.button("TRIGGER EMERGENCY STOP", width="stretch"):
                app.paper_broker.activate_emergency_stop("Dashboard button")
                st.rerun()

    # Cached fast analysis on first load; lazy-load Paper Path B only when needed
    if (
        "analysis_out" not in st.session_state
        or st.session_state["analysis_out"]["analysis_mode"] != analysis_mode
    ):
        st.session_state["analysis_out"] = _cached_analysis_cycle(analysis_mode)
    analysis_out = st.session_state["analysis_out"]

    needs_paper_out = active_section in {"8. Historical Backtesting", "9. Paper Trading"}
    if needs_paper_out and (
        "paper_out" not in st.session_state
        or st.session_state["paper_out"]["paper_mode"] != paper_mode
    ):
        st.session_state["paper_out"] = _cached_paper_preview(paper_mode)
    paper_out = st.session_state.get("paper_out")
    portfolio = app.db.get_portfolio_state()
    trades = app.db.get_trades()
    daily_pnl = app.db.get_daily_realized_pnl()
    perf = compute_performance_summary(trades, float(portfolio["initial_capital_inr"]))

    # ------------------------------------------------------------------
    # 1. Market Overview
    # ------------------------------------------------------------------
    if active_section == "1. Market Overview":
        st.header("1. Market Overview")
        st.caption("Visual separation: Left/Top cards reflect **Analysis Path A**; Paper KPIs below reflect **Paper Trading Path B**.")
        cols = st.columns(4)
        for idx, inst in enumerate(app.config.instruments):
            rep: AnalysisReport = analysis_out["reports"][inst]
            with cols[idx]:
                with st.container(border=True):
                    st.markdown(f"**{rep.display_name}**")
                    st.caption(f"`{rep.display_status.value}` | `{rep.data_source}`")
                    px = rep.indicator_readings.get("close")
                    st.metric("Price", f"₹{px:,.2f}" if px else "N/A", rep.market_trend.value)
                    st.caption(f"Vol: {rep.volatility}")

        st.divider()
        st.subheader("Paper Trading Summary (Path B — Simulated Only)")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Paper Equity", f"₹{portfolio['equity_inr']:,.2f}")
        k2.metric("Daily Realized P&L", f"₹{daily_pnl:,.2f}")
        k3.metric("Overall Net P&L", f"₹{perf.net_pnl_inr:,.2f}")
        k4.metric("Open Simulated Positions", f"{portfolio['open_positions_count']} / {app.config.risk.max_open_positions}")

    # ------------------------------------------------------------------
    # 2. NIFTY 50 Analysis
    # ------------------------------------------------------------------
    elif active_section == "2. NIFTY 50 Analysis":
        st.header("2. NIFTY 50 Analysis (Personal Analysis Path)")
        _render_analysis_panel(app, "NIFTY50", analysis_out, tf_choice)

    # ------------------------------------------------------------------
    # 3. SENSEX Analysis
    # ------------------------------------------------------------------
    elif active_section == "3. SENSEX Analysis":
        st.header("3. SENSEX Analysis (Personal Analysis Path)")
        _render_analysis_panel(app, "SENSEX", analysis_out, tf_choice)

    # ------------------------------------------------------------------
    # 4. Indian Options Research
    # ------------------------------------------------------------------
    elif active_section == "4. Indian Options Research":
        st.header("4. Indian Options Research (NIFTY & SENSEX)")
        opt_inst = st.selectbox("Index", options=["NIFTY50", "SENSEX"])
        opt_rep = analysis_out["options_reports"][opt_inst]
        _status_badge(opt_rep.status, opt_rep.data_source)
        for lim in opt_rep.limitations:
            st.warning(lim)

        if opt_rep.contract_count > 0:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Contracts", str(opt_rep.contract_count))
            m2.metric("PCR (OI)", f"{opt_rep.pcr_oi:.3f}" if opt_rep.pcr_oi is not None else "N/A")
            m3.metric("Max CE OI", f"{opt_rep.max_ce_oi_strike:,.0f}" if opt_rep.max_ce_oi_strike else "N/A")
            m4.metric("Max PE OI", f"{opt_rep.max_pe_oi_strike:,.0f}" if opt_rep.max_pe_oi_strike else "N/A")
            m5.metric("Max Pain", f"{opt_rep.estimated_max_pain:,.0f}" if opt_rep.estimated_max_pain else "N/A")

            for obs in opt_rep.observations:
                st.markdown(f"- {obs}")

            oc_df = pd.DataFrame(
                [
                    {
                        "Symbol": c.tradingsymbol,
                        "Type": c.option_type,
                        "Expiry": c.expiry,
                        "Strike": c.strike,
                        "LTP": c.ltp,
                        "Bid": c.bid,
                        "Ask": c.ask,
                        "OI": c.oi,
                        "OI Chg": c.oi_change,
                        "Volume": c.volume,
                        "IV": c.iv,
                        "Delta": c.delta,
                        "Gamma": c.gamma,
                        "Theta": c.theta,
                        "Vega": c.vega,
                        "Indicative Only": c.is_simulated,
                    }
                    for c in opt_rep.contracts
                ]
            )
            st.dataframe(oc_df, width="stretch")
        else:
            st.info("Option-chain contracts unavailable for this mode/feed (unavailable fields are never fabricated).")

    # ------------------------------------------------------------------
    # 5. MCX Crude Oil
    # ------------------------------------------------------------------
    elif active_section == "5. MCX Crude Oil":
        st.header("5. MCX Crude Oil Analysis")
        _render_analysis_panel(app, "CRUDEOIL", analysis_out, tf_choice)
        mcx_meta = analysis_out["bundles"]["CRUDEOIL"].extra_metadata.get("mcx_contract")
        if mcx_meta:
            st.subheader("MCX Contract Specifications")
            st.json(mcx_meta)

    # ------------------------------------------------------------------
    # 6. Bitcoin
    # ------------------------------------------------------------------
    elif active_section == "6. Bitcoin":
        st.header("6. Bitcoin (BTC/INR — CoinDCX)")
        _render_analysis_panel(app, "BTCINR", analysis_out, tf_choice)
        depth = analysis_out["bundles"]["BTCINR"].market_depth
        if depth:
            st.subheader("CoinDCX Public Orderbook / Market Depth Snapshot")
            st.json(depth)

    # ------------------------------------------------------------------
    # 7. AI Market Intelligence
    # ------------------------------------------------------------------
    elif active_section == "7. AI Market Intelligence":
        st.header("7. AI Market Intelligence (Walk-Forward Research)")
        st.warning(
            "AI/ML predictions are strictly separated from verified indicator observations and "
            "evaluated using purged chronological & walk-forward splits. They do NOT guarantee future returns."
        )
        ml_inst = st.selectbox("Instrument", options=list(app.config.instruments.keys()))
        bundle = analysis_out["bundles"][ml_inst]
        _status_badge(bundle.display_status, bundle.data_source)
        df_ml = bundle.frames.get(app.config.strategy.primary_timeframe)
        if bundle.validation.is_valid and df_ml is not None and not df_ml.empty:
            assessment = app.ml_suite.assess_current_state(df_ml, include_walk_forward=True)
            wf = assessment.diagnostics or app.ml_suite.evaluate_walk_forward(df_ml)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Regime", assessment.regime_label)
            c2.metric("Trend Up Score", f"{assessment.trend_up_score:.1f}%" if assessment.trend_up_score is not None else "N/A")
            c3.metric("Volatility Forecast", f"{assessment.forecast_volatility_pct:.3f}%" if assessment.forecast_volatility_pct is not None else "N/A")
            c4.metric("Signal Quality", f"{assessment.signal_quality_score:.1f}/100" if assessment.signal_quality_score is not None else "N/A")
            if assessment.pattern_summary:
                st.info(
                    f"Pattern Similarity ({assessment.pattern_summary.similar_bars_found} bars): "
                    f"Historical Up Rate = {assessment.pattern_summary.historical_up_rate:.1f}%, "
                    f"Median Fwd Return = {assessment.pattern_summary.median_forward_return_pct:.3f}%"
                )
            st.json(wf)
        else:
            st.info("ML evaluation requires a valid candle series.")

    # ------------------------------------------------------------------
    # 8. Historical Backtesting
    # ------------------------------------------------------------------
    elif active_section == "8. Historical Backtesting":
        st.header("8. Historical Backtesting (Zero Look-Ahead)")
        bt_inst = st.selectbox("Instrument", options=list(app.config.instruments.keys()))
        bt_cap = st.number_input("Initial Backtest Capital (₹)", min_value=5000.0, value=float(portfolio["initial_capital_inr"]), step=5000.0)
        bundle = paper_out["bundles"].get(bt_inst)
        if bundle:
            _status_badge(bundle.display_status, bundle.data_source)
        if st.button("Run Causal Backtest"):
            bt_bundle = app.market_service.fetch_paper_bundle(bt_inst, paper_mode=paper_mode, limit=400)
            df_bt = bt_bundle.frames.get(app.config.strategy.primary_timeframe)
            if not bt_bundle.validation.is_valid or df_bt is None or df_bt.empty:
                st.error("Authorized historical/demo candle dataset unavailable for backtesting.")
            else:
                res = app.backtester.run(bt_inst, df_bt, initial_capital_inr=bt_cap)
                st.info(" | ".join(res.warnings))
                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Final Equity", f"₹{res.final_equity_inr:,.2f}")
                b2.metric("Trades / Risk Rejected", f"{res.summary.total_trades} / {res.rejected_signals_count}")
                b3.metric("Win Rate", f"{res.summary.win_rate_pct:.1f}%")
                b4.metric("Max Drawdown", f"{res.summary.max_drawdown_pct:.2f}%")
                if not res.equity_curve.empty:
                    fig_eq = go.Figure()
                    fig_eq.add_trace(go.Scatter(x=res.equity_curve["timestamp"], y=res.equity_curve["equity"], name="Equity (₹)"))
                    fig_eq.update_layout(template="plotly_dark", height=320, title="Simulated Historical Equity Curve")
                    st.plotly_chart(fig_eq, width="stretch")
                st.dataframe(app.backtester.compare_strategies(bt_inst, df_bt, initial_capital_inr=bt_cap), width="stretch")

    # ------------------------------------------------------------------
    # 9. Paper Trading
    # ------------------------------------------------------------------
    elif active_section == "9. Paper Trading":
        st.header("9. Paper Trading (Path B — Demo / Historical CSV Only)")
        st.info(f"Active Paper Dataset Mode: `{paper_mode}`. Restricted Zerodha/LIVE feeds are strictly blocked.")
        new_cap = st.number_input("Reset Virtual Capital (₹)", min_value=5000.0, value=float(portfolio["initial_capital_inr"]), step=5000.0)
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            if st.button("Reset Paper Account", width="stretch"):
                app.db.reset_paper_portfolio(new_cap)
                st.rerun()
        with col_p2:
            if st.button("Export Sample CSVs", width="stretch"):
                export_demo_samples(app.config.historical_csv_dir)
                st.success("Sample CSVs exported.")

        st.subheader("Paper-Eligible Signals")
        for inst, sig in paper_out["signals"].items():
            with st.container(border=True):
                st.markdown(f"**{inst}** — `{sig.direction.value}` | `{sig.data_status.value}` (`{sig.data_source}`) | Score `{sig.confidence_score:.1f}`")
                st.caption("Reasons: " + "; ".join(sig.strategy_reasons[:3]))
                if sig.is_actionable and st.button(f"Simulate Entry ({inst})", key=f"paper_btn_{inst}"):
                    pos, rr = app.paper_broker.open(sig)
                    if pos:
                        st.success(f"Opened SIMULATED position {pos.position_id} ({pos.quantity:g} @ ₹{pos.entry_price:,.2f})")
                    else:
                        st.warning(f"Rejected: {'; '.join(rr.reasons)}")

        st.subheader("Open Simulated Positions")
        open_positions = app.db.get_open_positions()
        if open_positions:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ID": p.position_id,
                            "Symbol": p.trade_symbol,
                            "Source": p.data_source,
                            "Dir": p.direction,
                            "Qty": p.quantity,
                            "Entry": p.entry_price,
                            "Mark": p.current_price,
                            "SL": p.stop_loss,
                            "T1": p.target_1,
                            "Unrealized P&L (₹)": p.unrealized_pnl_inr,
                        }
                        for p in open_positions
                    ]
                ),
                width="stretch",
            )
            sel_close = st.selectbox("Select Position to Close", [p.position_id for p in open_positions])
            if st.button("Close Simulated Position"):
                target = next(p for p in open_positions if p.position_id == sel_close)
                tr = app.paper_broker.close(target, target.current_price, "MANUAL_DASHBOARD_EXIT")
                st.success(f"Closed {tr.trade_id} | Net P&L ₹{tr.net_pnl_inr:,.2f}")
                st.rerun()
        else:
            st.caption("No open simulated positions.")

    # ------------------------------------------------------------------
    # 10. Portfolio Analytics
    # ------------------------------------------------------------------
    elif active_section == "10. Portfolio Analytics":
        st.header("10. Portfolio Analytics (Simulated Paper Ledger)")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Closed Trades", str(perf.total_trades))
        c2.metric("Win Rate", f"{perf.win_rate_pct:.1f}%")
        c3.metric("Profit Factor", f"{perf.profit_factor:.2f}" if perf.profit_factor != float("inf") else "INF")
        c4.metric("Max Drawdown", f"{perf.max_drawdown_pct:.2f}%")
        c5.metric("Net P&L (₹)", f"₹{perf.net_pnl_inr:,.2f}")

        if trades:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Trade ID": t.trade_id,
                            "Symbol": t.trade_symbol,
                            "Source": t.data_source,
                            "Direction": t.direction,
                            "Net P&L (₹)": t.net_pnl_inr,
                            "Costs (₹)": t.total_costs_inr,
                            "R": t.r_multiple,
                            "Exit Reason": t.exit_reason,
                            "Exit Time": t.exit_timestamp.strftime("%Y-%m-%d %H:%M"),
                        }
                        for t in trades
                    ]
                ),
                width="stretch",
            )
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Strategy-wise Performance**")
                st.dataframe(strategy_breakdown(trades), width="stretch")
            with col_b:
                st.markdown("**Daily Performance Report**")
                st.dataframe(daily_performance_report(trades), width="stretch")
        else:
            st.info("No closed simulated trades recorded yet.")

    # ------------------------------------------------------------------
    # 11. Telegram Alerts
    # ------------------------------------------------------------------
    elif active_section == "11. Telegram Alerts":
        st.header("11. Telegram Alerts")
        st.caption(f"Telegram Configured: `{app.telegram.is_configured}` | Enabled: `{app.config.telegram.enabled}`")
        if st.button("Send Test Telegram Notification"):
            res = app.telegram.test_notification()
            if res.get("sent"):
                st.success("Telegram test notification sent.")
            else:
                st.warning(f"{res.get('status')}: {res.get('detail')}")

    # ------------------------------------------------------------------
    # 12. Data Source Status
    # ------------------------------------------------------------------
    elif active_section == "12. Data Source Status":
        st.header("12. Data Source Provenance & Permission Matrix")
        rows = []
        for inst, bundle in analysis_out["bundles"].items():
            d = bundle.declaration
            rows.append(
                {
                    "Instrument": d.instrument,
                    "Adapter": d.data_source,
                    "Status": d.display_status.value,
                    "Type": d.data_type,
                    "Live/Hist/Demo": d.historical_or_live,
                    "Freshness": d.freshness,
                    "Paper Permitted": d.paper_trading_permitted,
                    "Latest Timestamp": d.timestamp.isoformat() if d.timestamp else "N/A",
                    "Permissions / Restrictions": d.permissions_or_restrictions,
                    "Error": d.error_status or "",
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch")

    # ------------------------------------------------------------------
    # 13. Risk Monitor
    # ------------------------------------------------------------------
    elif active_section == "13. Risk Monitor":
        st.header("13. Risk Monitor & Audit Log")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Max Risk / Trade", f"{app.config.risk.max_risk_per_trade_pct * 100:.2f}%")
        r2.metric("Daily Loss Cap", f"{app.config.risk.daily_max_loss_pct * 100:.2f}%")
        r3.metric("Emergency Stop", "ACTIVE" if app.paper_broker.is_emergency_stop_active() else "STANDBY")
        r4.metric("Daily Kill Switch", "ACTIVE" if app.paper_broker.is_daily_kill_switch_active() else "STANDBY")

        events = app.db.get_risk_events(limit=50)
        if events:
            st.dataframe(pd.DataFrame(events), width="stretch")
        else:
            st.info("No risk or compliance rejection events logged yet.")

    # ------------------------------------------------------------------
    # 14. System Health
    # ------------------------------------------------------------------
    elif active_section == "14. System Health":
        st.header("14. System Health & Compliance Lock Check")
        st.json(app.health_check())


if __name__ == "__main__":
    main()
