"""Timezone-aware time utilities and per-instrument trading hours checks."""

from __future__ import annotations

from datetime import datetime, time
from typing import Tuple
from zoneinfo import ZoneInfo

from marketpilot.models import InstrumentSpec

IST = ZoneInfo("Asia/Kolkata")


def now_ist() -> datetime:
    """Return current timezone-aware datetime in IST (Asia/Kolkata)."""
    return datetime.now(IST)


def ensure_ist(dt: datetime) -> datetime:
    """Convert naive or aware datetime into IST timezone-aware datetime."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=IST)
    return dt.astimezone(IST)


def _parse_hhmm(hhmm: str) -> time:
    parts = hhmm.strip().split(":")
    return time(hour=int(parts[0]), minute=int(parts[1]))


def is_market_open(
    instrument: InstrumentSpec, at_time: datetime | None = None
) -> Tuple[bool, str]:
    """Check whether the given instrument is within its configured IST trading hours."""
    ts = ensure_ist(at_time) if at_time else now_ist()
    th = instrument.trading_hours
    if ts.weekday() not in th.days:
        return False, (
            f"{instrument.display_name} closed on weekday={ts.strftime('%A')} "
            f"(session {th.open_time}-{th.close_time} IST)"
        )

    open_t = _parse_hhmm(th.open_time)
    close_t = _parse_hhmm(th.close_time)
    if th.open_time == "00:00" and th.close_time == "23:59":
        return True, f"{instrument.display_name} 24x7 market open"

    current_t = ts.time().replace(tzinfo=None)
    if open_t <= current_t <= close_t:
        return True, f"{instrument.display_name} open ({th.open_time}-{th.close_time} IST)"
    return False, (
        f"{instrument.display_name} outside session hours "
        f"({th.open_time}-{th.close_time} IST); current IST={ts.strftime('%H:%M')}"
    )


def timeframe_to_minutes(timeframe: str) -> int:
    """Convert timeframe string (5m, 15m, 1h, 1d) into minutes."""
    tf = timeframe.strip().lower()
    if tf.endswith("m"):
        return int(tf[:-1])
    if tf.endswith("h"):
        return int(tf[:-1]) * 60
    if tf.endswith("d"):
        return int(tf[:-1]) * 1440
    raise ValueError(f"Unsupported timeframe '{timeframe}'")
