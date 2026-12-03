"""Compliance, architectural separation, adapter, options research, & dashboard tests."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from marketpilot.alerts.telegram import TelegramNotifier
from marketpilot.analysis.nifty import Nifty50Analyzer
from marketpilot.analysis.options_research import IndianOptionsResearcher
from marketpilot.analysis.sensex import SensexAnalyzer
from marketpilot.app import MarketPilotApp
from marketpilot.brokers.coindcx import CoinDCXMarketData
from marketpilot.brokers.mcx import MCXMarketData
from marketpilot.brokers.zerodha import ZerodhaAnalysisAdapter
from marketpilot.config import TelegramConfig, load_config
from marketpilot.data.adapters import (
    DemoMarketData,
    HistoricalCSVMarketData,
    UserProvidedMarketData,
)
from marketpilot.data.demo_data import export_demo_samples
from marketpilot.data.market_service import MarketDataService
from marketpilot.models import DataStatus, Direction, FeedStatus, MarketTrend, TradeSignal
from marketpilot.paper_trading.engine import PaperBroker, SourceRestrictionError
from marketpilot.utils.time_utils import IST


def test_zerodha_live_analysis_cannot_call_paper_broker_open(tmp_path: Path):
    """PROVES Zerodha live-data analysis path never calls PaperBroker.open()."""
    cfg = load_config()
    cfg.db_path = tmp_path / "sep.db"
    app = MarketPilotApp(cfg)

    with patch.object(app.paper_broker, "open", wraps=app.paper_broker.open) as open_spy:
        out_a = app.run_personal_analysis_cycle(analysis_mode="LIVE_ANALYSIS", notify=False)
        out_b = app.run_scan_cycle(execute_paper=True, data_mode="LIVE_ANALYSIS")
        assert open_spy.call_count == 0
        assert out_a["path"] == "PERSONAL_ANALYSIS_ONLY"
        assert out_b["path"] == "PERSONAL_ANALYSIS_ONLY"
        assert out_a["reports"]["NIFTY50"].linked_to_paper_broker is False


def test_paper_broker_rejects_zerodha_and_live_sources_without_fallback(tmp_path: Path):
    """PROVES PaperBroker rejects restricted/live signals, logs audit event, and never falls back."""
    cfg = load_config()
    cfg.db_path = tmp_path / "gate.db"
    app = MarketPilotApp(cfg)

    zerodha_signal = TradeSignal(
        signal_id="SIG-Z-1",
        instrument="NIFTY50",
        direction=Direction.CALL,
        entry_low=24490.0,
        entry_high=24510.0,
        entry_price=24500.0,
        stop_loss=24450.0,
        target_1=24600.0,
        target_2=24650.0,
        risk_reward_ratio=2.0,
        confidence_score=75.0,
        strategy_name="MTF_CONFLUENCE_V2",
        strategy_reasons=["Test live signal"],
        market_trend=MarketTrend.BULLISH,
        signal_timestamp=datetime(2026, 12, 2, 11, 0, tzinfo=IST),
        invalidation_conditions=["SL hit"],
        data_source="ZerodhaAnalysisAdapter",
        data_status=DataStatus.LIVE_DATA,
        paper_trading_permitted=False,
        is_simulated=False,
    )

    pos, res = app.paper_broker.open(zerodha_signal)
    assert pos is None
    assert res.approved is False
    assert "COMPLIANCE GATE" in res.reasons[0]

    events = app.db.get_risk_events()
    assert any(e["event_type"] == "SOURCE_RESTRICTED_REJECTED" for e in events)
    assert app.db.get_portfolio_state()["open_positions_count"] == 0

    with pytest.raises(SourceRestrictionError):
        app.paper_broker.open(zerodha_signal, raise_on_restricted=True)


def test_restricted_live_data_never_silently_becomes_demo_or_historical(tmp_path: Path):
    cfg = load_config()
    cfg.db_path = tmp_path / "nofallback.db"
    service = MarketDataService(cfg)

    # Attempting to request LIVE on paper path returns ACCESS_RESTRICTED with empty frames
    paper_live = service.fetch_paper_bundle("NIFTY50", paper_mode="LIVE")
    assert paper_live.display_status == DataStatus.ACCESS_RESTRICTED
    assert paper_live.validation.status == FeedStatus.ACCESS_RESTRICTED
    assert paper_live.frames == {}
    assert paper_live.paper_trading_permitted is False

    # LIVE_ANALYSIS without Zerodha credentials returns ACCESS_RESTRICTED (never Demo fallback)
    ana_live = service.fetch_analysis_bundle("NIFTY50", analysis_mode="LIVE_ANALYSIS")
    assert ana_live.display_status == DataStatus.ACCESS_RESTRICTED
    assert ana_live.frames == {}


def test_zerodha_requires_personal_analysis_flag_and_never_invents_greeks():
    cfg = load_config()
    mock_session = MagicMock()
    adapter_unacked = ZerodhaAnalysisAdapter(
        api_key="k", access_token="t", instruments=cfg.instruments,
        personal_analysis_only=False, session=mock_session,
    )
    assert adapter_unacked.effective_status == DataStatus.ACCESS_RESTRICTED
    with pytest.raises(PermissionError, match="ACCESS RESTRICTED"):
        adapter_unacked.fetch_ohlcv("NIFTY50")

    # Authorized quote option chain leaves unavailable Greeks/IV as None (never fabricated)
    inst_resp = MagicMock(status_code=200, text="instrument_token,tradingsymbol,name,expiry,strike,instrument_type,lot_size\n1,NIFTY26DEC24500CE,NIFTY,2026-12-31,24500,CE,65\n")
    quote_resp = MagicMock(status_code=200)
    quote_resp.json.return_value = {
        "status": "success",
        "data": {
            "NFO:NIFTY26DEC24500CE": {
                "last_price": 140.0,
                "oi": 500000,
                "volume": 120000,
                "depth": {"buy": [{"price": 139.5}], "sell": [{"price": 140.5}]},
            }
        },
    }
    mock_session.request.side_effect = [inst_resp, quote_resp]
    adapter_ok = ZerodhaAnalysisAdapter(
        api_key="k", access_token="t", instruments=cfg.instruments,
        personal_analysis_only=True, session=mock_session,
    )
    chain = adapter_ok.fetch_option_chain("NIFTY50", spot_price=24500.0)
    assert len(chain) == 1
    assert chain[0].ltp == 140.0
    assert chain[0].iv is None
    assert chain[0].delta is None
    assert chain[0].gamma is None
    assert chain[0].theta is None
    assert chain[0].vega is None
    assert chain[0].oi_change is None


def test_all_six_adapters_declare_provenance_and_permissions(tmp_path: Path):
    cfg = load_config()
    export_demo_samples(tmp_path / "samples", bars=80)

    demo = DemoMarketData(reference_time=datetime(2026, 12, 2, 15, 0, tzinfo=IST))
    d_decl = demo.declare_metadata("NIFTY50")
    assert d_decl.data_source == "DemoMarketData"
    assert d_decl.display_status == DataStatus.DEMO_DATA
    assert d_decl.paper_trading_permitted is True

    hist = HistoricalCSVMarketData(csv_dir=tmp_path / "samples")
    assert len(hist.fetch_ohlcv("NIFTY50", "15m", limit=50)) == 50
    h_decl = hist.declare_metadata("NIFTY50")
    assert h_decl.display_status == DataStatus.HISTORICAL_DATA
    assert h_decl.paper_trading_permitted is True

    (tmp_path / "imports").mkdir()
    (tmp_path / "imports" / "btcinr.csv").write_text(
        (tmp_path / "samples" / "btcinr_5m_sample.csv").read_text(), encoding="utf-8"
    )
    user_csv = UserProvidedMarketData(csv_dir=tmp_path / "imports")
    assert len(user_csv.fetch_ohlcv("BTCINR", "15m", limit=50)) == 50
    u_decl = user_csv.declare_metadata("BTCINR")
    assert u_decl.data_source == "UserProvidedMarketData"
    assert u_decl.paper_trading_permitted is True

    mcx = MCXMarketData(instrument_spec=cfg.instruments["CRUDEOIL"])
    assert mcx.contract_spec.lot_size_barrels == 10
    assert mcx.paper_trading_permitted is False
    with pytest.raises(PermissionError, match="WTI/Brent"):
        mcx.fetch_ohlcv("CRUDEOIL")


def test_coindcx_orderbook_and_market_details():
    mock_session = MagicMock()
    ob_resp = MagicMock(status_code=200)
    ob_resp.json.return_value = {
        "timestamp": 1796199300000,
        "bids": {"8200000.0": "0.25", "8199500.0": "0.50"},
        "asks": {"8201000.0": "0.30", "8202000.0": "0.40"},
    }
    mock_session.get.return_value = ob_resp

    cdx = CoinDCXMarketData(session=mock_session)
    ob = cdx.fetch_orderbook(depth=20)
    assert ob["best_bid"] == 8200000.0
    assert ob["best_ask"] == 8201000.0
    assert ob["bid_levels"] == 2
    assert cdx.paper_trading_permitted is False


def test_nifty_sensex_analyzers_and_options_researcher():
    cfg = load_config()
    ref = datetime(2026, 12, 2, 14, 30, tzinfo=IST)
    service = MarketDataService(cfg, demo_adapter=DemoMarketData(reference_time=ref))

    nifty_bundle = service.fetch_analysis_bundle("NIFTY50", analysis_mode="DEMO", reference_time=ref)
    sensex_bundle = service.fetch_analysis_bundle("SENSEX", analysis_mode="DEMO", reference_time=ref)

    nifty_rep = Nifty50Analyzer(cfg.strategy).analyze(cfg.instruments["NIFTY50"], nifty_bundle)
    sensex_rep = SensexAnalyzer(cfg.strategy).analyze(cfg.instruments["SENSEX"], sensex_bundle)

    assert nifty_rep.linked_to_paper_broker is False
    assert sensex_rep.linked_to_paper_broker is False
    assert nifty_rep.display_status == DataStatus.DEMO_DATA
    assert "rsi_14" in nifty_rep.indicator_readings

    oc_rep = IndianOptionsResearcher().analyze_chain(
        "NIFTY50",
        nifty_bundle.option_chain,
        nifty_bundle.spot_price,
        nifty_bundle.data_source,
        nifty_bundle.display_status,
    )
    assert oc_rep.contract_count > 0
    assert oc_rep.pcr_oi is not None
    assert oc_rep.is_indicative_only is True

    # Unavailable chain never fabricates contracts
    empty_rep = IndianOptionsResearcher().analyze_chain(
        "NIFTY50", [], None, "ZerodhaAnalysisAdapter", DataStatus.ACCESS_RESTRICTED
    )
    assert empty_rep.status == DataStatus.ACCESS_RESTRICTED
    assert empty_rep.contract_count == 0


def test_telegram_includes_source_and_mode_labels():
    cfg = load_config()
    ref = datetime(2026, 12, 2, 14, 30, tzinfo=IST)
    service = MarketDataService(cfg, demo_adapter=DemoMarketData(reference_time=ref))
    bundle = service.fetch_analysis_bundle("NIFTY50", analysis_mode="DEMO", reference_time=ref)
    rep = Nifty50Analyzer(cfg.strategy).analyze(cfg.instruments["NIFTY50"], bundle)

    msg = TelegramNotifier.format_analysis_message(rep)
    assert "MARKETPILOT AI" in msg
    assert "Instrument: NIFTY 50" in msg
    assert "Source: DEMO DATA" in msg
    assert "Mode: ANALYSIS ONLY" in msg
    assert "No live orders placed." in msg


def test_dashboard_exposes_all_14_sections():
    from marketpilot.dashboard import app as dash_app

    assert len(dash_app.SECTIONS) == 14
    expected_keywords = [
        "Market Overview",
        "NIFTY 50 Analysis",
        "SENSEX Analysis",
        "Indian Options Research",
        "MCX Crude Oil",
        "Bitcoin",
        "AI Market Intelligence",
        "Historical Backtesting",
        "Paper Trading",
        "Portfolio Analytics",
        "Telegram Alerts",
        "Data Source Status",
        "Risk Monitor",
        "System Health",
    ]
    for kw, sec in zip(expected_keywords, dash_app.SECTIONS):
        assert kw in sec
