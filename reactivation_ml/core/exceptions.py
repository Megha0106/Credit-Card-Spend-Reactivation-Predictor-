"""Custom exceptions for clearer error handling across the pipeline."""

from __future__ import annotations


class ReactivationError(Exception):
    """Base class for all package-specific errors."""


class DataIngestionError(ReactivationError):
    """Raised when the dataset cannot be loaded or fails basic validation."""


class FeatureEngineeringError(ReactivationError):
    """Raised when feature construction fails."""


class ModelTrainingError(ReactivationError):
    """Raised when model training cannot complete."""


class InferenceError(ReactivationError):
    """Raised when a prediction cannot be produced."""
