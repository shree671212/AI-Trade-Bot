"""Logging utilities with automatic secret redaction and structured formatting."""

from __future__ import annotations

import logging
import os
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Iterable, List


class SecretRedactingFilter(logging.Filter):
    """Masks known secrets and token patterns from all log records."""

    _PATTERN_REPLACEMENTS = [
        (re.compile(r"bot\d+:[A-Za-z0-9_-]{20,}"), "bot***REDACTED***"),
        (re.compile(r"(api[_-]?key|api[_-]?secret|access[_-]?token|token|password|secret)\s*[=:]\s*([^\s,;]+)", re.IGNORECASE),
         r"\1=***REDACTED***"),
    ]

    def __init__(self, secrets: Iterable[str] | None = None) -> None:
        super().__init__()
        self._secrets: List[str] = [s for s in (secrets or []) if s and len(s) >= 4]

    def update_secrets(self, secrets: Iterable[str]) -> None:
        self._secrets = [s for s in secrets if s and len(s) >= 4]

    def redact(self, text: str) -> str:
        masked = text
        for secret in self._secrets:
            if secret in masked:
                masked = masked.replace(secret, "***REDACTED***")
        for pattern, replacement in self._PATTERN_REPLACEMENTS:
            masked = pattern.sub(replacement, masked)
        return masked

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
            redacted_msg = self.redact(msg)
            if redacted_msg != msg:
                record.msg = redacted_msg
                record.args = ()
            if record.exc_info and record.exc_text:
                record.exc_text = self.redact(record.exc_text)
        except Exception:
            pass
        return True


_GLOBAL_SECRET_FILTER = SecretRedactingFilter()


def register_secret_values(secrets: Iterable[str]) -> None:
    """Register runtime secret strings so they are masked from all logs."""
    _GLOBAL_SECRET_FILTER.update_secrets(secrets)


def redact_text(text: str) -> str:
    """Convenience function for redacting arbitrary text."""
    return _GLOBAL_SECRET_FILTER.redact(text)


def setup_logging(
    log_dir: str | Path = "logs",
    level: str = "INFO",
    log_file: str = "marketpilot.log",
) -> logging.Logger:
    """Configure root logger with console and rotating file handlers."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    root = logging.getLogger("marketpilot")
    root.setLevel(numeric_level)
    root.propagate = False

    if not root.handlers:
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S%z",
        )

        console_handler = logging.StreamHandler()
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(fmt)
        console_handler.addFilter(_GLOBAL_SECRET_FILTER)

        file_handler = RotatingFileHandler(
            os.path.join(str(log_dir), log_file),
            maxBytes=2 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(fmt)
        file_handler.addFilter(_GLOBAL_SECRET_FILTER)

        root.addHandler(console_handler)
        root.addHandler(file_handler)

    return root
