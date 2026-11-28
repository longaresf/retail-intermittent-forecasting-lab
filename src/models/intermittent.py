"""Croston-family forecasting methods for intermittent demand."""

from __future__ import annotations

import numpy as np


def _observations(history: np.ndarray) -> np.ndarray:
    """Validate a demand history while retaining unknown periods as gaps."""
    values = np.asarray(history, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("At least one known demand observation is required.")
    if np.any(finite < 0):
        raise ValueError("Demand values must be non-negative.")
    return values


def croston(
    history: np.ndarray,
    horizon: int,
    seasonal_period: int = 7,
    alpha: float = 0.1,
) -> np.ndarray:
    """Forecast demand using smoothed nonzero size divided by interval."""
    del seasonal_period
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1].")
    values = _observations(history)
    first = next(
        (i for i, value in enumerate(values) if np.isfinite(value) and value > 0),
        None,
    )
    if first is None:
        return np.zeros(horizon, dtype=float)

    size = float(values[first])
    interval = float(np.isfinite(values[: first + 1]).sum())
    elapsed = 1.0
    for value in values[first + 1 :]:
        if not np.isfinite(value):
            continue
        if value > 0:
            size += alpha * (float(value) - size)
            interval += alpha * (elapsed - interval)
            elapsed = 1.0
        else:
            elapsed += 1.0
    rate = size / max(interval, 1e-12)
    return np.repeat(rate, horizon)


def sba(
    history: np.ndarray,
    horizon: int,
    seasonal_period: int = 7,
    alpha: float = 0.1,
) -> np.ndarray:
    """Apply the Syntetos-Boylan bias correction to Croston's estimate."""
    forecast = croston(history, horizon, seasonal_period, alpha)
    return forecast * (1.0 - alpha / 2.0)


def tsb(
    history: np.ndarray,
    horizon: int,
    seasonal_period: int = 7,
    alpha: float = 0.1,
    beta: float = 0.1,
) -> np.ndarray:
    """Forecast smoothed occurrence probability times smoothed demand size."""
    del seasonal_period
    if not 0 < alpha <= 1 or not 0 < beta <= 1:
        raise ValueError("alpha and beta must be in (0, 1].")
    values = _observations(history)
    first = next(
        (i for i, value in enumerate(values) if np.isfinite(value) and value > 0),
        None,
    )
    if first is None:
        return np.zeros(horizon, dtype=float)

    known_periods = int(np.isfinite(values[: first + 1]).sum())
    probability = 1.0 / float(known_periods)
    size = float(values[first])
    for value in values[first + 1 :]:
        if not np.isfinite(value):
            continue
        occurrence = 1.0 if value > 0 else 0.0
        probability += beta * (occurrence - probability)
        if occurrence:
            size += alpha * (float(value) - size)
    return np.repeat(max(probability * size, 0.0), horizon)
