"""Reusable metric helpers for summarising model and data quality numbers."""

from __future__ import annotations


def format_metrics(metrics):
    parts = [f"{name}={value:.4f}" for name, value in metrics.items()]
    return " | ".join(parts)


def passes_thresholds(metrics, min_f1, min_auc):
    return metrics.get("f1", 0.0) >= min_f1 and metrics.get("roc_auc", 0.0) >= min_auc
