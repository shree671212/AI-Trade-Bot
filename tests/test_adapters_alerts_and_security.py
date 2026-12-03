"""Tests for Kite/CoinDCX adapters, Telegram secret protection, & safety locks."""

from __future__ import annotations

import logging
from datetime import datetime
from unittest.mock import MagicMock

import pytest

from marketpilot.alerts.telegram import TelegramNotifier
from marketpilot.brokers.coindcx import CoinDCXAdapter
from marketpilot.brokers.zerodha import ZerodhaKiteAdapter
from marketpilot.config import LiveTradingForbiddenError, TelegramConfig, load_config
from marketpilot.data.market_service import MarketDataService
from marketpilot.models import FeedStatus
from marketpilot.utils.logging_utils import SecretRedactingFilter, register_secret_values
from marketpilot.utils.time_utils import IST


def test_secret_redaction_filter_masks_tokens_and_keys():
    register_secret_values(["super_secret_kite_token_123", "987654:ABCdefGHIjklMNOpqrstUVwxyz"])
    flt = SecretRedactingFilter(["super_secret_kite_token_123", "987654:ABCdefGHIjklMNOpqrstUVwxyz"])
    record = logging.LogRecord(
        name="marketpilot.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Error calling https://api.telegram.org/bot987654:ABCdefGHIjklMNOpqrstUVwxyz/sendMessage with api_key=super_secret_kite_token_123",
        args=(),
        exc_info=None,
    )
    assert flt.filter(record) is True
    assert "super_secret_kite_token_123" not in record.msg
    assert "ABCdefGHIjklMNOpqrstUVwxyz" not in record.msg
    assert "REDACTED" in record.msg


def test_live_trading_mode_blocked_in_config(monkeypatch):
    monkeypatch.setenv("MARKETPILOT_TRADING_MODE", "LIVE")
    with pytest.raises(LiveTradingForbiddenError):
        load_config()


def test_zerodha_adapter_parses_official_kite_historical_format():
    cfg = load_config()
    mock_session = MagicMock()
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {
        "status": "success",
        "data": {
            "candles": [
                ["2026-12-02T09:15:00+0530", 24400.0, 24420.0, 24390.0, 24415.0, 120000],
                ["2026-12-02T09:30:00+0530", 24415.0, 24440.0, 24410.0, 24435.0, 135000],
            ]
        },
    }
    mock_session.request.return_value = resp

    adapter = ZerodhaKiteAdapter(
        api_key="test_kite_key",
        access_token="test_kite_token",
        instruments=cfg.instruments,
        session=mock_session,
    )
    df = adapter.fetch_ohlcv("NIFTY50", timeframe="15m", limit=10)
    assert len(df) == 2
    assert float(df["close"].iloc[-1]) == 24435.0
    call_kwargs = mock_session.request.call_args.kwargs
    assert call_kwargs["headers"]["X-Kite-Version"] == "3"
    assert call_kwargs["headers"]["Authorization"] == "token test_kite_key:test_kite_token"


def test_coindcx_adapter_ticker_candles_and_hmac_signature():
    mock_session = MagicMock()
    candles_resp = MagicMock()
    candles_resp.status_code = 200
    candles_resp.json.return_value = [
        {"open": 8200000, "high": 8215000, "low": 8195000, "close": 8210000, "volume": 1.25, "time": 1796199300000}
    ]
    mock_session.get.return_value = candles_resp

    bal_resp = MagicMock()
    bal_resp.status_code = 200
    bal_resp.json.return_value = [{"currency": "INR", "balance": 25000.0, "locked_balance": 0.0}]
    mock_session.post.return_value = bal_resp

    adapter = CoinDCXAdapter(
        api_key="cdx_key",
        api_secret="cdx_secret",
        session=mock_session,
    )
    df = adapter.fetch_ohlcv("BTCINR", "15m", limit=10)
    assert len(df) == 1
    assert float(df["close"].iloc[0]) == 8210000.0

    balances = adapter.fetch_readonly_balances()
    assert balances[0]["currency"] == "INR"
    post_headers = mock_session.post.call_args.kwargs["headers"]
    assert post_headers["X-AUTH-APIKEY"] == "cdx_key"
    assert len(post_headers["X-AUTH-SIGNATURE"]) == 64


def test_live_mode_never_silently_falls_back_to_demo_on_error():
    cfg = load_config()
    failing_kite = ZerodhaKiteAdapter("", "", cfg.instruments)
    service = MarketDataService(cfg, zerodha_adapter=failing_kite)

    bundle = service.fetch_market_bundle("NIFTY50", data_mode="LIVE")
    assert bundle.validation.is_valid is False
    assert bundle.validation.status == FeedStatus.ACCESS_RESTRICTED
    assert bundle.frames == {}


def test_telegram_notifier_disabled_and_send_formatting():
    tg_disabled = TelegramNotifier(TelegramConfig(enabled=False, bot_token="", chat_id=""))
    res = tg_disabled.send_message("hello")
    assert res["sent"] is False
    assert res["status"] == "DISABLED"

    mock_session = MagicMock()
    ok_resp = MagicMock()
    ok_resp.status_code = 200
    mock_session.post.return_value = ok_resp

    tg_live = TelegramNotifier(
        TelegramConfig(enabled=True, bot_token="123:testtoken", chat_id="999"),
        session=mock_session,
    )
    res_test = tg_live.test_notification()
    assert res_test["sent"] is True
    assert "No live orders placed." in mock_session.post.call_args.kwargs["json"]["text"]
