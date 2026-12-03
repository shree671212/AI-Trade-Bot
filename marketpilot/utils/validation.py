"""Market data validation, missing-bar detection, and staleness safeguards."""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

import numpy as np
import pandas as pd

from marketpilot.models import DataValidationReport, FeedStatus
from marketpilot.utils.time_utils import IST, ensure_ist, now_ist, timeframe_to_minutes

REQUIRED_OHLCV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def normalize_ohlcv_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize OHLCV DataFrame schema, types, sorting, and IST timezone."""
    if df is None or df.empty:
        return pd.DataFrame(columns=REQUIRED_OHLCV_COLUMNS)

    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    if "time" in out.columns and "timestamp" not in out.columns:
        out = out.rename(columns={"time": "timestamp"})
    if "date" in out.columns and "timestamp" not in out.columns:
        out = out.rename(columns={"date": "timestamp"})

    missing_cols = [c for c in REQUIRED_OHLCV_COLUMNS if c not in out.columns]
    if missing_cols:
        raise ValueError(f"OHLCV data missing required columns: {missing_cols}")

    ts = pd.to_datetime(out["timestamp"], utc=False, errors="coerce")
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(IST)
    else:
        ts = ts.dt.tz_convert(IST)
    out["timestamp"] = ts

    for col in ["open", "high", "low", "close", "volume"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.sort_values("timestamp").reset_index(drop=True)
    return out


def validate_ohlcv(
    df: Optional[pd.DataFrame],
    timeframe: str = "15m",
    max_age_seconds: Optional[int] = None,
    reference_time: Optional[datetime] = None,
    is_demo: bool = False,
    min_bars: int = 50,
) -> DataValidationReport:
    """Validate OHLCV integrity, missing gaps, and freshness.

    When max_age_seconds is provided and !is_demo, stale data marks the feed
    STALE so actionable signals are halted cleanly.
    """
    if df is None or df.empty:
        return DataValidationReport(
            is_valid=False,
            status=FeedStatus.UNAVAILABLE,
            issues=["No candle data returned from feed."],
        )

    issues: List[str] = []
    try:
        norm = normalize_ohlcv_dataframe(df)
    except ValueError as exc:
        return DataValidationReport(
            is_valid=False,
            status=FeedStatus.MISSING_DATA,
            issues=[str(exc)],
        )

    bar_count = len(norm)
    if norm["timestamp"].isna().any():
        issues.append("Contains invalid or unparseable timestamps.")
    if norm[["open", "high", "low", "close", "volume"]].isna().any().any():
        issues.append("Contains NaN values in OHLCV columns.")
    if (norm[["open", "high", "low", "close"]] <= 0).any().any():
        issues.append("Contains non-positive price values.")
    if (norm["volume"] < 0).any():
        issues.append("Contains negative volume values.")

    if norm["timestamp"].duplicated().any():
        issues.append("Contains duplicate candle timestamps.")

    ohlc_bad = (
        (norm["high"] < norm[["open", "close"]].max(axis=1))
        | (norm["low"] > norm[["open", "close"]].min(axis=1))
        | (norm["high"] < norm["low"])
    )
    if ohlc_bad.any():
        issues.append(f"Found {int(ohlc_bad.sum())} bars with inconsistent OHLC bounds.")

    if bar_count < min_bars:
        issues.append(f"Insufficient bars ({bar_count} < {min_bars} required for indicators).")

    # Missing-bar detection within continuous intraday sessions
    missing_bars = 0
    if bar_count >= 2:
        tf_min = timeframe_to_minutes(timeframe)
        diffs_min = norm["timestamp"].diff().dropna().dt.total_seconds() / 60.0
        # Ignore overnight/weekend gaps (> 4 hours); count intra-session skips
        intra_gaps = diffs_min[(diffs_min > tf_min * 1.5) & (diffs_min <= 240)]
        if not intra_gaps.empty:
            missing_bars = int(np.sum(np.round(intra_gaps / tf_min) - 1))
            if missing_bars > 0:
                issues.append(
                    f"Detected approximately {missing_bars} missing intra-session bar(s)."
                )

    latest_ts: Optional[datetime] = (
        norm["timestamp"].iloc[-1].to_pydatetime() if pd.notna(norm["timestamp"].iloc[-1]) else None
    )
    age_seconds: Optional[float] = None
    if latest_ts is not None:
        ref = ensure_ist(reference_time) if reference_time else now_ist()
        age_seconds = (ref - ensure_ist(latest_ts)).total_seconds()

    # Check hard structural errors first
    structural_errors = [
        i for i in issues if "missing intra-session" not in i.lower()
    ]
    if structural_errors:
        return DataValidationReport(
            is_valid=False,
            status=FeedStatus.MISSING_DATA,
            issues=issues,
            latest_timestamp=latest_ts,
            age_seconds=age_seconds,
            bar_count=bar_count,
            missing_bars_detected=missing_bars,
        )

    if not is_demo and max_age_seconds is not None and age_seconds is not None:
        if age_seconds > max_age_seconds:
            issues.append(
                f"Market feed is STALE (last candle age {age_seconds:.0f}s > {max_age_seconds}s)."
            )
            return DataValidationReport(
                is_valid=False,
                status=FeedStatus.STALE,
                issues=issues,
                latest_timestamp=latest_ts,
                age_seconds=age_seconds,
                bar_count=bar_count,
                missing_bars_detected=missing_bars,
            )

    status = FeedStatus.DEMO if is_demo else FeedStatus.HEALTHY
    return DataValidationReport(
        is_valid=True,
        status=status,
        issues=issues,
        latest_timestamp=latest_ts,
        age_seconds=age_seconds,
        bar_count=bar_count,
        missing_bars_detected=missing_bars,
    )
