"""SQLite persistence layer for MarketPilot AI paper trading & state."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from marketpilot.models import PaperPosition, PaperTrade, PositionStatus, TradeSignal
from marketpilot.utils.time_utils import ensure_ist, now_ist


class DatabaseManager:
    """Thread-safe SQLite manager for portfolio, signals, positions, trades, and safety state."""

    def __init__(self, db_path: str | Path, initial_capital_inr: float = 25000.0) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initial_capital_inr = float(initial_capital_inr)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), timeout=15.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS portfolio_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    initial_capital_inr REAL NOT NULL,
                    cash_balance_inr REAL NOT NULL,
                    realized_pnl_inr REAL NOT NULL DEFAULT 0.0,
                    total_costs_inr REAL NOT NULL DEFAULT 0.0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS app_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS signals (
                    signal_id TEXT PRIMARY KEY,
                    instrument TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    entry_low REAL,
                    entry_high REAL,
                    entry_price REAL,
                    stop_loss REAL,
                    target_1 REAL,
                    target_2 REAL,
                    risk_reward_ratio REAL NOT NULL,
                    confidence_score REAL NOT NULL,
                    strategy_name TEXT NOT NULL,
                    market_trend TEXT NOT NULL,
                    signal_timestamp TEXT NOT NULL,
                    data_source TEXT NOT NULL,
                    is_simulated INTEGER NOT NULL DEFAULT 1,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS positions (
                    position_id TEXT PRIMARY KEY,
                    signal_id TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    trade_symbol TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    strategy_name TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    target_1 REAL NOT NULL,
                    target_2 REAL NOT NULL,
                    entry_timestamp TEXT NOT NULL,
                    entry_cost_inr REAL NOT NULL,
                    risk_amount_inr REAL NOT NULL,
                    status TEXT NOT NULL,
                    current_price REAL NOT NULL,
                    unrealized_pnl_inr REAL NOT NULL DEFAULT 0.0,
                    target_1_hit INTEGER NOT NULL DEFAULT 0,
                    is_simulated INTEGER NOT NULL DEFAULT 1,
                    data_source TEXT NOT NULL DEFAULT 'DemoMarketData',
                    notes TEXT NOT NULL DEFAULT 'PAPER / SIMULATED'
                );

                CREATE TABLE IF NOT EXISTS trades (
                    trade_id TEXT PRIMARY KEY,
                    position_id TEXT NOT NULL,
                    signal_id TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    trade_symbol TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    strategy_name TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    exit_price REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    target_1 REAL NOT NULL,
                    target_2 REAL NOT NULL,
                    entry_timestamp TEXT NOT NULL,
                    exit_timestamp TEXT NOT NULL,
                    exit_reason TEXT NOT NULL,
                    gross_pnl_inr REAL NOT NULL,
                    total_costs_inr REAL NOT NULL,
                    net_pnl_inr REAL NOT NULL,
                    risk_amount_inr REAL NOT NULL,
                    r_multiple REAL NOT NULL,
                    is_simulated INTEGER NOT NULL DEFAULT 1,
                    data_source TEXT NOT NULL DEFAULT 'DemoMarketData'
                );

                CREATE TABLE IF NOT EXISTS risk_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    instrument TEXT,
                    message TEXT NOT NULL,
                    details_json TEXT
                );
                """
            )
            now_str = now_ist().isoformat()
            row = conn.execute("SELECT id FROM portfolio_state WHERE id = 1").fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO portfolio_state (
                        id, initial_capital_inr, cash_balance_inr,
                        realized_pnl_inr, total_costs_inr, updated_at
                    ) VALUES (1, ?, ?, 0.0, 0.0, ?)
                    """,
                    (self.initial_capital_inr, self.initial_capital_inr, now_str),
                )
            defaults = {
                "emergency_stop": "false",
                "daily_kill_switch": "false",
                "daily_kill_switch_date": now_ist().strftime("%Y-%m-%d"),
            }
            for k, v in defaults.items():
                conn.execute(
                    "INSERT OR IGNORE INTO app_state (key, value, updated_at) VALUES (?, ?, ?)",
                    (k, v, now_str),
                )
            # Safe forward migration if upgrading an existing DB file
            for tbl in ("positions", "trades"):
                cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
                if "data_source" not in cols:
                    conn.execute(
                        f"ALTER TABLE {tbl} ADD COLUMN data_source TEXT NOT NULL DEFAULT 'DemoMarketData'"
                    )
            sig_cols = {r["name"]: r["notnull"] for r in conn.execute("PRAGMA table_info(signals)").fetchall()}
            if sig_cols.get("entry_low") == 1:
                conn.executescript(
                    """
                    ALTER TABLE signals RENAME TO _signals_old;
                    CREATE TABLE signals (
                        signal_id TEXT PRIMARY KEY,
                        instrument TEXT NOT NULL,
                        direction TEXT NOT NULL,
                        timeframe TEXT NOT NULL,
                        entry_low REAL,
                        entry_high REAL,
                        entry_price REAL,
                        stop_loss REAL,
                        target_1 REAL,
                        target_2 REAL,
                        risk_reward_ratio REAL NOT NULL,
                        confidence_score REAL NOT NULL,
                        strategy_name TEXT NOT NULL,
                        market_trend TEXT NOT NULL,
                        signal_timestamp TEXT NOT NULL,
                        data_source TEXT NOT NULL,
                        is_simulated INTEGER NOT NULL DEFAULT 1,
                        payload_json TEXT NOT NULL
                    );
                    INSERT INTO signals SELECT * FROM _signals_old;
                    DROP TABLE _signals_old;
                    """
                )

    def reset_paper_portfolio(self, initial_capital_inr: Optional[float] = None) -> None:
        cap = float(initial_capital_inr if initial_capital_inr is not None else self.initial_capital_inr)
        now_str = now_ist().isoformat()
        with self._conn() as conn:
            conn.execute("DELETE FROM positions")
            conn.execute("DELETE FROM trades")
            conn.execute("DELETE FROM signals")
            conn.execute("DELETE FROM risk_events")
            conn.execute(
                """
                UPDATE portfolio_state
                SET initial_capital_inr = ?, cash_balance_inr = ?,
                    realized_pnl_inr = 0.0, total_costs_inr = 0.0, updated_at = ?
                WHERE id = 1
                """,
                (cap, cap, now_str),
            )
            conn.execute(
                "UPDATE app_state SET value = 'false', updated_at = ? WHERE key IN ('emergency_stop', 'daily_kill_switch')",
                (now_str,),
            )

    def get_portfolio_state(self) -> Dict[str, Any]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM portfolio_state WHERE id = 1").fetchone()
            open_pos = conn.execute(
                "SELECT COALESCE(SUM(unrealized_pnl_inr), 0.0) AS u_pnl, COUNT(*) AS cnt FROM positions WHERE status = 'OPEN'"
            ).fetchone()
            state = dict(row)
            unrealized = float(open_pos["u_pnl"] or 0.0)
            state["unrealized_pnl_inr"] = unrealized
            state["open_positions_count"] = int(open_pos["cnt"] or 0)
            state["equity_inr"] = float(state["cash_balance_inr"]) + unrealized
            return state

    def update_portfolio_cash_and_pnl(
        self,
        cash_delta: float,
        realized_pnl_delta: float = 0.0,
        cost_delta: float = 0.0,
    ) -> None:
        now_str = now_ist().isoformat()
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE portfolio_state
                SET cash_balance_inr = cash_balance_inr + ?,
                    realized_pnl_inr = realized_pnl_inr + ?,
                    total_costs_inr = total_costs_inr + ?,
                    updated_at = ?
                WHERE id = 1
                """,
                (cash_delta, realized_pnl_delta, cost_delta, now_str),
            )

    def get_state_value(self, key: str, default: str = "") -> str:
        with self._conn() as conn:
            row = conn.execute("SELECT value FROM app_state WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def set_state_value(self, key: str, value: str) -> None:
        now_str = now_ist().isoformat()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO app_state (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, value, now_str),
            )

    def save_signal(self, signal: TradeSignal) -> None:
        payload = {
            "strategy_reasons": signal.strategy_reasons,
            "invalidation_conditions": signal.invalidation_conditions,
            "ml_regime": signal.ml_regime,
            "ml_quality_score": signal.ml_quality_score,
            "ml_disclaimer": signal.ml_disclaimer,
            "mode_label": signal.mode_label,
            "metadata": signal.metadata,
        }
        if signal.option_idea:
            c = signal.option_idea.contract
            payload["option_idea"] = {
                "tradingsymbol": c.tradingsymbol,
                "strike": c.strike,
                "option_type": c.option_type,
                "expiry": c.expiry,
                "ltp": c.ltp,
                "iv": c.iv,
                "oi": c.oi,
                "lot_size": c.lot_size,
                "rationale": signal.option_idea.rationale,
            }
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO signals (
                    signal_id, instrument, direction, timeframe, entry_low, entry_high,
                    entry_price, stop_loss, target_1, target_2, risk_reward_ratio,
                    confidence_score, strategy_name, market_trend, signal_timestamp,
                    data_source, is_simulated, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    signal.signal_id,
                    signal.instrument,
                    signal.direction.value,
                    signal.timeframe,
                    signal.entry_low,
                    signal.entry_high,
                    signal.entry_price,
                    signal.stop_loss,
                    signal.target_1,
                    signal.target_2,
                    signal.risk_reward_ratio,
                    signal.confidence_score,
                    signal.strategy_name,
                    signal.market_trend.value,
                    ensure_ist(signal.signal_timestamp).isoformat(),
                    signal.data_source,
                    1 if signal.is_simulated else 0,
                    json.dumps(payload, default=str),
                ),
            )

    def get_recent_signals(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM signals ORDER BY signal_timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["payload"] = json.loads(d.pop("payload_json", "{}") or "{}")
                out.append(d)
            return out

    def get_last_actionable_signal(
        self, instrument: str, direction: str
    ) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT * FROM signals
                WHERE instrument = ? AND direction = ?
                ORDER BY signal_timestamp DESC LIMIT 1
                """,
                (instrument, direction),
            ).fetchone()
            return dict(row) if row else None

    def save_position(self, pos: PaperPosition) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO positions (
                    position_id, signal_id, instrument, trade_symbol, direction,
                    strategy_name, quantity, entry_price, stop_loss, target_1, target_2,
                    entry_timestamp, entry_cost_inr, risk_amount_inr, status,
                    current_price, unrealized_pnl_inr, target_1_hit, is_simulated, data_source, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pos.position_id,
                    pos.signal_id,
                    pos.instrument,
                    pos.trade_symbol,
                    pos.direction,
                    pos.strategy_name,
                    pos.quantity,
                    pos.entry_price,
                    pos.stop_loss,
                    pos.target_1,
                    pos.target_2,
                    ensure_ist(pos.entry_timestamp).isoformat(),
                    pos.entry_cost_inr,
                    pos.risk_amount_inr,
                    pos.status.value,
                    pos.current_price,
                    pos.unrealized_pnl_inr,
                    1 if pos.target_1_hit else 0,
                    1 if pos.is_simulated else 0,
                    pos.data_source,
                    pos.notes,
                ),
            )

    def get_open_positions(self, instrument: Optional[str] = None) -> List[PaperPosition]:
        with self._conn() as conn:
            if instrument:
                rows = conn.execute(
                    "SELECT * FROM positions WHERE status = 'OPEN' AND instrument = ? ORDER BY entry_timestamp ASC",
                    (instrument,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM positions WHERE status = 'OPEN' ORDER BY entry_timestamp ASC"
                ).fetchall()
            return [self._row_to_position(r) for r in rows]

    @staticmethod
    def _row_to_position(row: sqlite3.Row) -> PaperPosition:
        return PaperPosition(
            position_id=row["position_id"],
            signal_id=row["signal_id"],
            instrument=row["instrument"],
            trade_symbol=row["trade_symbol"],
            direction=row["direction"],
            strategy_name=row["strategy_name"],
            quantity=float(row["quantity"]),
            entry_price=float(row["entry_price"]),
            stop_loss=float(row["stop_loss"]),
            target_1=float(row["target_1"]),
            target_2=float(row["target_2"]),
            entry_timestamp=ensure_ist(datetime.fromisoformat(row["entry_timestamp"])),
            entry_cost_inr=float(row["entry_cost_inr"]),
            risk_amount_inr=float(row["risk_amount_inr"]),
            status=PositionStatus(row["status"]),
            current_price=float(row["current_price"]),
            unrealized_pnl_inr=float(row["unrealized_pnl_inr"]),
            target_1_hit=bool(row["target_1_hit"]),
            is_simulated=bool(row["is_simulated"]),
            data_source=row["data_source"] if "data_source" in row.keys() else "DemoMarketData",
            notes=row["notes"],
        )

    def save_trade(self, trade: PaperTrade) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO trades (
                    trade_id, position_id, signal_id, instrument, trade_symbol,
                    direction, strategy_name, quantity, entry_price, exit_price,
                    stop_loss, target_1, target_2, entry_timestamp, exit_timestamp,
                    exit_reason, gross_pnl_inr, total_costs_inr, net_pnl_inr,
                    risk_amount_inr, r_multiple, is_simulated, data_source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trade.trade_id,
                    trade.position_id,
                    trade.signal_id,
                    trade.instrument,
                    trade.trade_symbol,
                    trade.direction,
                    trade.strategy_name,
                    trade.quantity,
                    trade.entry_price,
                    trade.exit_price,
                    trade.stop_loss,
                    trade.target_1,
                    trade.target_2,
                    ensure_ist(trade.entry_timestamp).isoformat(),
                    ensure_ist(trade.exit_timestamp).isoformat(),
                    trade.exit_reason,
                    trade.gross_pnl_inr,
                    trade.total_costs_inr,
                    trade.net_pnl_inr,
                    trade.risk_amount_inr,
                    trade.r_multiple,
                    1 if trade.is_simulated else 0,
                    trade.data_source,
                ),
            )

    def get_trades(self, limit: int = 500) -> List[PaperTrade]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM trades ORDER BY exit_timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._row_to_trade(r) for r in rows]

    @staticmethod
    def _row_to_trade(row: sqlite3.Row) -> PaperTrade:
        return PaperTrade(
            trade_id=row["trade_id"],
            position_id=row["position_id"],
            signal_id=row["signal_id"],
            instrument=row["instrument"],
            trade_symbol=row["trade_symbol"],
            direction=row["direction"],
            strategy_name=row["strategy_name"],
            quantity=float(row["quantity"]),
            entry_price=float(row["entry_price"]),
            exit_price=float(row["exit_price"]),
            stop_loss=float(row["stop_loss"]),
            target_1=float(row["target_1"]),
            target_2=float(row["target_2"]),
            entry_timestamp=ensure_ist(datetime.fromisoformat(row["entry_timestamp"])),
            exit_timestamp=ensure_ist(datetime.fromisoformat(row["exit_timestamp"])),
            exit_reason=row["exit_reason"],
            gross_pnl_inr=float(row["gross_pnl_inr"]),
            total_costs_inr=float(row["total_costs_inr"]),
            net_pnl_inr=float(row["net_pnl_inr"]),
            risk_amount_inr=float(row["risk_amount_inr"]),
            r_multiple=float(row["r_multiple"]),
            is_simulated=bool(row["is_simulated"]),
            data_source=row["data_source"] if "data_source" in row.keys() else "DemoMarketData",
        )

    def get_daily_realized_pnl(self, date_ist: Optional[str] = None) -> float:
        target_date = date_ist or now_ist().strftime("%Y-%m-%d")
        with self._conn() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(net_pnl_inr), 0.0) AS pnl FROM trades WHERE substr(exit_timestamp, 1, 10) = ?",
                (target_date,),
            ).fetchone()
            return float(row["pnl"] or 0.0)

    def log_risk_event(
        self,
        event_type: str,
        message: str,
        instrument: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO risk_events (event_timestamp, event_type, instrument, message, details_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    now_ist().isoformat(),
                    event_type,
                    instrument,
                    message,
                    json.dumps(details or {}, default=str),
                ),
            )

    def get_risk_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM risk_events ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]
