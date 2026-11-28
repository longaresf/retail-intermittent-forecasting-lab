"""Classical univariate baselines for daily demand."""

from __future__ import annotations

import numpy as np


def _valid_values(history: np.ndarray) -> np.ndarray:
    """Return finite, non-negative historical demand values."""
    values = np.asarray(history, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("At least one known demand observation is required.")
    if np.any(values < 0):
        raise ValueError("Demand values must be non-negative.")
    return values


def naive(history: np.ndarray, horizon: int, seasonal_period: int = 7) -> np.ndarray:
    """Repeat the most recent known demand."""
    del seasonal_period
    return np.repeat(_valid_values(history)[-1], horizon).astype(float)


def seasonal_naive(
    history: np.ndarray,
    horizon: int,
    seasonal_period: int = 7,
) -> np.ndarray:
    """Repeat the latest known seasonal cycle, preserving calendar alignment."""
    values = np.asarray(history, dtype=float)
    valid_positions = np.flatnonzero(np.isfinite(values))
    if valid_positions.size == 0:
        raise ValueError("At least one known demand observation is required.")
    if seasonal_period < 1:
        raise ValueError("seasonal_period must be positive.")
    forecast = []
    for step in range(horizon):
        position = len(values) - seasonal_period + (step % seasonal_period)
        if position < 0 or not np.isfinite(values[position]):
            forecast.append(_valid_values(values)[-1])
        else:
            forecast.append(values[position])
    return np.asarray(forecast, dtype=float)


def moving_average(
    history: np.ndarray,
    horizon: int,
    seasonal_period: int = 7,
    window: int = 28,
) -> np.ndarray:
    """Repeat the average of the latest known observations in a fixed window."""
    del seasonal_period
    if window < 1:
        raise ValueError("window must be positive.")
    values = np.asarray(history, dtype=float)[-window:]
    valid = values[np.isfinite(values)]
    if valid.size == 0:
        raise ValueError("At least one known demand observation is required.")
    return np.repeat(float(np.mean(valid)), horizon)


def temporal_aggregation(
    history: np.ndarray,
    horizon: int,
    seasonal_period: int = 7,
    aggregation_period: int = 7,
    buckets: int = 4,
) -> np.ndarray:
    """Forecast average daily demand from recent non-overlapping aggregates."""
    del seasonal_period
    if aggregation_period < 1 or buckets < 1:
        raise ValueError("aggregation_period and buckets must be positive.")
    values = np.asarray(history, dtype=float)
    complete = values[-(aggregation_period * buckets) :]
    aggregate_means: list[float] = []
    for start in range(0, len(complete), aggregation_period):
        chunk = complete[start : start + aggregation_period]
        valid = chunk[np.isfinite(chunk)]
        if valid.size:
            aggregate_means.append(float(np.mean(valid)))
    if not aggregate_means:
        raise ValueError("At least one known demand observation is required.")
    daily_mean = float(np.mean(aggregate_means))
    return np.repeat(max(daily_mean, 0.0), horizon)
