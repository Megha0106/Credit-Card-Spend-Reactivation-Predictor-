"""
Centralised logging configuration.

Provides `get_logger(name)` returning a logger that writes structured, timestamped
records to stdout with meaningful levels (INFO / WARNING / ERROR). Used across all
critical modules (data ingestion, feature engineering, training, inference).
"""

from __future__ import annotations

import logging
import sys

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_configured = False


def _configure_root() -> None:
    global _configured
    if _configured:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
    root = logging.getLogger("reactivation_ml")
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    root.propagate = False
    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger under the `reactivation_ml` root."""
    _configure_root()
    return logging.getLogger(f"reactivation_ml.{name}")
