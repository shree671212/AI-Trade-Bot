"""Abstract execution interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict


class BaseExecutionAdapter(ABC):
    """Defines order placement boundary; live implementation stays disabled."""

    @abstractmethod
    def place_order(self, **kwargs: Any) -> Dict[str, Any]:
        """Submit an order request."""

    @abstractmethod
    def is_live_enabled(self) -> bool:
        """Return whether real-money broker execution is enabled."""
