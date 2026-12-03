"""Configuration management for MarketPilot AI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from dotenv import load_dotenv

from marketpilot.models import CostConfig, InstrumentSpec, TradingHoursSpec
from marketpilot.utils.logging_utils import register_secret_values

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent


class LiveTradingForbiddenError(RuntimeError):
    """Raised if configuration attempts to enable live real-money execution."""


@dataclass
class RiskConfig:
    max_risk_per_trade_pct: float = 0.005
    daily_max_loss_pct: float = 0.02
    max_open_positions: int = 2
    min_risk_reward_ratio: float = 2.0
    require_stop_loss: bool = True
    allow_averaging_down: bool = False
    allow_martingale: bool = False
    revenge_cooldown_minutes: int = 30
    consecutive_loss_cooldown_threshold: int = 2
    stale_data_max_age_seconds: Dict[str, int] = field(
        default_factory=lambda: {
            "NIFTY50": 300,
            "SENSEX": 300,
            "CRUDEOIL": 300,
            "BTCINR": 180,
        }
    )


@dataclass
class StrategyConfig:
    timeframes: List[str] = field(default_factory=lambda: ["5m", "15m", "1h"])
    primary_timeframe: str = "15m"
    min_signal_confidence: float = 60.0
    min_confirming_factors: int = 3
    duplicate_signal_cooldown_minutes: int = 30
    ema_fast: int = 9
    ema_mid: int = 21
    ema_slow: int = 50
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    atr_period: int = 14
    bb_period: int = 20
    bb_std: float = 2.0
    adx_period: int = 14
    volume_sma_period: int = 20
    sr_lookback_bars: int = 50


@dataclass
class MLConfig:
    enabled: bool = True
    min_training_bars: int = 180
    train_ratio: float = 0.6
    val_ratio: float = 0.2
    test_ratio: float = 0.2
    purge_bars: int = 4
    walk_forward_splits: int = 3
    horizon_bars: int = 4


@dataclass
class TelegramConfig:
    enabled: bool = False
    bot_token: str = ""
    chat_id: str = ""
    timeout_seconds: int = 10
    max_retries: int = 2


@dataclass
class CredentialsConfig:
    kite_api_key: str = ""
    kite_api_secret: str = ""
    kite_access_token: str = ""
    zerodha_personal_analysis_only: bool = False
    coindcx_api_key: str = ""
    coindcx_api_secret: str = ""


@dataclass
class AppConfig:
    project_root: Path
    app_name: str = "MarketPilot AI"
    version: str = "2.0.0"
    trading_mode: str = "PAPER"
    data_mode: str = "DEMO"
    paper_data_mode: str = "DEMO"       # DEMO | HISTORICAL_CSV | USER_CSV
    analysis_data_mode: str = "DEMO"    # DEMO | HISTORICAL_CSV | USER_CSV | LIVE_ANALYSIS
    timezone: str = "Asia/Kolkata"
    db_path: Path = Path("data/marketpilot.db")
    historical_csv_dir: Path = Path("data/samples")
    user_csv_dir: Path = Path("data/imports")
    log_dir: Path = Path("logs")
    log_level: str = "INFO"
    initial_capital_inr: float = 25000.0
    currency: str = "INR"
    risk: RiskConfig = field(default_factory=RiskConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    ml: MLConfig = field(default_factory=MLConfig)
    telegram: TelegramConfig = field(default_factory=TelegramConfig)
    credentials: CredentialsConfig = field(default_factory=CredentialsConfig)
    instruments: Dict[str, InstrumentSpec] = field(default_factory=dict)

    def resolve_path(self, path: str | Path) -> Path:
        p = Path(path)
        return p if p.is_absolute() else (self.project_root / p)


def _parse_instrument(symbol: str, raw: Dict[str, Any]) -> InstrumentSpec:
    th = raw.get("trading_hours_ist", {})
    trading_hours = TradingHoursSpec(
        days=list(th.get("days", [0, 1, 2, 3, 4])),
        open_time=str(th.get("open", "09:15")),
        close_time=str(th.get("close", "15:30")),
    )
    c = raw.get("costs", {})
    costs = CostConfig(
        brokerage_per_order_inr=float(c.get("brokerage_per_order_inr", 0.0)),
        stt_sell_pct=float(c.get("stt_sell_pct", 0.0)),
        ctt_sell_pct=float(c.get("ctt_sell_pct", 0.0)),
        exchange_txn_pct=float(c.get("exchange_txn_pct", 0.0)),
        sebi_turnover_pct=float(c.get("sebi_turnover_pct", 0.000001)),
        gst_pct=float(c.get("gst_pct", 0.18)),
        stamp_duty_buy_pct=float(c.get("stamp_duty_buy_pct", 0.0)),
        maker_taker_fee_pct=float(c.get("maker_taker_fee_pct", 0.0)),
        gst_on_fee_pct=float(c.get("gst_on_fee_pct", 0.0)),
        tds_sell_pct=float(c.get("tds_sell_pct", 0.0)),
        slippage_bps=float(c.get("slippage_bps", 10.0)),
    )
    return InstrumentSpec(
        symbol=symbol,
        display_name=str(raw.get("display_name", symbol)),
        exchange=str(raw.get("exchange", "NSE")),
        derivatives_exchange=str(raw.get("derivatives_exchange", raw.get("exchange", "NSE"))),
        instrument_type=str(raw.get("instrument_type", "SPOT")),
        quote_currency=str(raw.get("quote_currency", "INR")),
        lot_size=float(raw.get("lot_size", 1)),
        min_qty=float(raw.get("min_qty", 1)),
        qty_step=float(raw.get("qty_step", 1)),
        tick_size=float(raw.get("tick_size", 0.05)),
        supported_directions=list(raw.get("supported_directions", ["LONG", "SHORT"])),
        supported_order_types=list(raw.get("supported_order_types", ["LIMIT", "MARKET"])),
        trading_hours=trading_hours,
        costs=costs,
        kite_spot_symbol=raw.get("kite_spot_symbol"),
        kite_instrument_token=raw.get("kite_instrument_token"),
        coindcx_market=raw.get("coindcx_market"),
        coindcx_pair=raw.get("coindcx_pair"),
        mcx_contract_symbol=raw.get("mcx_contract_symbol"),
    )


def load_config(
    config_path: Optional[str | Path] = None,
    env_path: Optional[str | Path] = None,
    project_root: Optional[Path] = None,
) -> AppConfig:
    """Load configuration from config.yaml and environment (.env) with safety locks."""
    root = Path(project_root) if project_root else DEFAULT_PROJECT_ROOT
    resolved_env = Path(env_path) if env_path else (root / ".env")
    if resolved_env.exists():
        load_dotenv(resolved_env, override=False)

    resolved_cfg = Path(config_path) if config_path else (root / "config.yaml")
    raw_yaml: Dict[str, Any] = {}
    if resolved_cfg.exists():
        with resolved_cfg.open("r", encoding="utf-8") as fh:
            raw_yaml = yaml.safe_load(fh) or {}

    app_raw = raw_yaml.get("app", {})
    acct_raw = raw_yaml.get("account", {})
    risk_raw = raw_yaml.get("risk", {})
    strat_raw = raw_yaml.get("strategy", {})
    ind_raw = strat_raw.get("indicators", {})
    ml_raw = raw_yaml.get("ml", {})
    tg_raw = raw_yaml.get("telegram", {})
    inst_raw = raw_yaml.get("instruments", {})

    trading_mode = os.getenv(
        "MARKETPILOT_TRADING_MODE", str(app_raw.get("trading_mode", "PAPER"))
    ).strip().upper()
    if trading_mode != "PAPER":
        raise LiveTradingForbiddenError(
            f"Unsupported MARKETPILOT_TRADING_MODE='{trading_mode}'. "
            "MarketPilot AI is strictly locked to PAPER trading mode."
        )

    data_mode = os.getenv(
        "MARKETPILOT_DATA_MODE", str(app_raw.get("data_mode", "DEMO"))
    ).strip().upper()
    if data_mode not in {"DEMO", "CSV", "LIVE", "HISTORICAL_CSV", "USER_CSV", "LIVE_ANALYSIS"}:
        data_mode = "DEMO"

    paper_data_mode = os.getenv(
        "MARKETPILOT_PAPER_DATA_MODE", str(app_raw.get("paper_data_mode", "DEMO"))
    ).strip().upper()
    if paper_data_mode not in {"DEMO", "HISTORICAL_CSV", "USER_CSV"}:
        paper_data_mode = "DEMO"

    analysis_data_mode = os.getenv(
        "MARKETPILOT_ANALYSIS_DATA_MODE",
        str(app_raw.get("analysis_data_mode", "DEMO")),
    ).strip().upper()
    if analysis_data_mode not in {"DEMO", "HISTORICAL_CSV", "USER_CSV", "LIVE_ANALYSIS"}:
        analysis_data_mode = "DEMO"

    db_rel = os.getenv("MARKETPILOT_DB_PATH", str(app_raw.get("db_path", "data/marketpilot.db")))
    hist_rel = str(app_raw.get("historical_csv_dir", "data/samples"))
    user_csv_rel = os.getenv("MARKETPILOT_USER_CSV_DIR", str(app_raw.get("user_csv_dir", "data/imports")))
    log_dir_rel = str(app_raw.get("log_dir", "logs"))
    log_level = os.getenv("MARKETPILOT_LOG_LEVEL", str(app_raw.get("log_level", "INFO"))).upper()

    z_ack = os.getenv("ZERODHA_PERSONAL_ANALYSIS_ONLY", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }

    creds = CredentialsConfig(
        kite_api_key=os.getenv("KITE_API_KEY", "").strip(),
        kite_api_secret=os.getenv("KITE_API_SECRET", "").strip(),
        kite_access_token=os.getenv("KITE_ACCESS_TOKEN", "").strip(),
        zerodha_personal_analysis_only=z_ack,
        coindcx_api_key=os.getenv("COINDCX_API_KEY", "").strip(),
        coindcx_api_secret=os.getenv("COINDCX_API_SECRET", "").strip(),
    )

    tg_enabled_env = os.getenv("TELEGRAM_ENABLED")
    tg_enabled = (
        tg_enabled_env.strip().lower() in {"1", "true", "yes", "on"}
        if tg_enabled_env is not None
        else bool(tg_raw.get("enabled", False))
    )
    tg = TelegramConfig(
        enabled=tg_enabled,
        bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        chat_id=os.getenv("TELEGRAM_CHAT_ID", "").strip(),
        timeout_seconds=int(tg_raw.get("timeout_seconds", 10)),
        max_retries=int(tg_raw.get("max_retries", 2)),
    )

    register_secret_values(
        [
            creds.kite_api_key,
            creds.kite_api_secret,
            creds.kite_access_token,
            creds.coindcx_api_key,
            creds.coindcx_api_secret,
            tg.bot_token,
        ]
    )

    risk_cfg = RiskConfig(
        max_risk_per_trade_pct=float(risk_raw.get("max_risk_per_trade_pct", 0.005)),
        daily_max_loss_pct=float(risk_raw.get("daily_max_loss_pct", 0.02)),
        max_open_positions=int(risk_raw.get("max_open_positions", 2)),
        min_risk_reward_ratio=float(risk_raw.get("min_risk_reward_ratio", 2.0)),
        require_stop_loss=bool(risk_raw.get("require_stop_loss", True)),
        allow_averaging_down=bool(risk_raw.get("allow_averaging_down", False)),
        allow_martingale=bool(risk_raw.get("allow_martingale", False)),
        revenge_cooldown_minutes=int(risk_raw.get("revenge_cooldown_minutes", 30)),
        consecutive_loss_cooldown_threshold=int(
            risk_raw.get("consecutive_loss_cooldown_threshold", 2)
        ),
        stale_data_max_age_seconds=dict(
            risk_raw.get(
                "stale_data_max_age_seconds",
                {"NIFTY50": 300, "SENSEX": 300, "CRUDEOIL": 300, "BTCINR": 180},
            )
        ),
    )

    strategy_cfg = StrategyConfig(
        timeframes=list(strat_raw.get("timeframes", ["5m", "15m", "1h"])),
        primary_timeframe=str(strat_raw.get("primary_timeframe", "15m")),
        min_signal_confidence=float(strat_raw.get("min_signal_confidence", 60.0)),
        min_confirming_factors=int(strat_raw.get("min_confirming_factors", 3)),
        duplicate_signal_cooldown_minutes=int(
            strat_raw.get("duplicate_signal_cooldown_minutes", 30)
        ),
        ema_fast=int(ind_raw.get("ema_fast", 9)),
        ema_mid=int(ind_raw.get("ema_mid", 21)),
        ema_slow=int(ind_raw.get("ema_slow", 50)),
        rsi_period=int(ind_raw.get("rsi_period", 14)),
        macd_fast=int(ind_raw.get("macd_fast", 12)),
        macd_slow=int(ind_raw.get("macd_slow", 26)),
        macd_signal=int(ind_raw.get("macd_signal", 9)),
        atr_period=int(ind_raw.get("atr_period", 14)),
        bb_period=int(ind_raw.get("bb_period", 20)),
        bb_std=float(ind_raw.get("bb_std", 2.0)),
        adx_period=int(ind_raw.get("adx_period", 14)),
        volume_sma_period=int(ind_raw.get("volume_sma_period", 20)),
        sr_lookback_bars=int(ind_raw.get("sr_lookback_bars", 50)),
    )

    ml_cfg = MLConfig(
        enabled=bool(ml_raw.get("enabled", True)),
        min_training_bars=int(ml_raw.get("min_training_bars", 180)),
        train_ratio=float(ml_raw.get("train_ratio", 0.6)),
        val_ratio=float(ml_raw.get("val_ratio", 0.2)),
        test_ratio=float(ml_raw.get("test_ratio", 0.2)),
        purge_bars=int(ml_raw.get("purge_bars", 4)),
        walk_forward_splits=int(ml_raw.get("walk_forward_splits", 3)),
        horizon_bars=int(ml_raw.get("horizon_bars", 4)),
    )

    instruments = {
        sym: _parse_instrument(sym, spec_dict) for sym, spec_dict in inst_raw.items()
    }

    def _res(rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else (root / p)

    return AppConfig(
        project_root=root,
        app_name=str(app_raw.get("name", "MarketPilot AI")),
        version=str(app_raw.get("version", "2.0.0")),
        trading_mode="PAPER",
        data_mode=data_mode,
        paper_data_mode=paper_data_mode,
        analysis_data_mode=analysis_data_mode,
        timezone=str(app_raw.get("timezone", "Asia/Kolkata")),
        db_path=_res(db_rel),
        historical_csv_dir=_res(hist_rel),
        user_csv_dir=_res(user_csv_rel),
        log_dir=_res(log_dir_rel),
        log_level=log_level,
        initial_capital_inr=float(acct_raw.get("initial_capital_inr", 25000.0)),
        currency=str(acct_raw.get("currency", "INR")),
        risk=risk_cfg,
        strategy=strategy_cfg,
        ml=ml_cfg,
        telegram=tg,
        credentials=creds,
        instruments=instruments,
    )
