"""Leakage-aware expanding and rolling-window time-series backtesting."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from src.config import ForecastConfig
from src.evaluation.metrics import point_metrics, quantile_metrics
from src.models.baselines import (
    moving_average,
    naive,
    seasonal_naive,
    temporal_aggregation,
)
from src.models.intermittent import croston, sba, tsb

ForecastFunction = Callable[[np.ndarray, int, int], np.ndarray]
MODEL_FUNCTIONS: dict[str, ForecastFunction] = {
    "naive": naive,
    "seasonal_naive": seasonal_naive,
    "moving_average": moving_average,
    "temporal_aggregation": temporal_aggregation,
    "croston": croston,
    "sba": sba,
    "tsb": tsb,
}


def _origin_indices(
    n_observations: int,
    min_train_size: int,
    horizon: int,
    step_size: int,
) -> list[int]:
    """Return forecast origins with a fully available test horizon."""
    if min_train_size < 1 or horizon < 1 or step_size < 1:
        raise ValueError("Training size, horizon, and step size must be positive.")
    return list(range(min_train_size, n_observations - horizon + 1, step_size))


def _calibration_residuals(
    model: ForecastFunction,
    history: np.ndarray,
    seasonal_period: int,
    window: int,
    min_train_size: int,
) -> np.ndarray:
    """Generate prior-only one-step errors for empirical quantile calibration."""
    first_origin = max(min_train_size, len(history) - window)
    residuals: list[float] = []
    for target_index in range(first_origin, len(history)):
        actual = history[target_index]
        if not np.isfinite(actual):
            continue
        fit_history = history[:target_index]
        if np.isfinite(fit_history).sum() == 0:
            continue
        prediction = float(model(fit_history, 1, seasonal_period)[0])
        residuals.append(float(actual - prediction))
    return np.asarray(residuals, dtype=float)


def backtest(
    data: pd.DataFrame,
    config: ForecastConfig,
    window_type: str = "expanding",
    model_names: tuple[str, ...] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run strict chronological folds and return forecasts and summary metrics.

    Each fold only exposes observations before its origin to the model and
    quantile calibrator. Stockout demand is unknown and omitted from scores.
    """
    if "demand" not in data.columns:
        raise ValueError("data must include a 'demand' column.")
    if not data.index.is_monotonic_increasing or data.index.has_duplicates:
        raise ValueError("Data must have unique, chronologically sorted dates.")
    if window_type not in {"expanding", "rolling"}:
        raise ValueError("window_type must be 'expanding' or 'rolling'.")
    if config.rolling_window < 1 or config.calibration_window < 1:
        raise ValueError("Rolling and calibration windows must be positive.")
    if config.seasonal_period < 1:
        raise ValueError("seasonal_period must be positive.")

    demand = data["demand"].to_numpy(dtype=float)
    selected_names = model_names or tuple(MODEL_FUNCTIONS)
    unknown_models = set(selected_names).difference(MODEL_FUNCTIONS)
    if unknown_models:
        raise ValueError(f"Unknown models: {sorted(unknown_models)}.")

    forecast_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    origins = _origin_indices(
        len(demand), config.min_train_size, config.horizon, config.step_size
    )
    for model_name in selected_names:
        model = MODEL_FUNCTIONS[model_name]
        for origin in origins:
            train_start = (
                max(0, origin - config.rolling_window)
                if window_type == "rolling"
                else 0
            )
            train = demand[train_start:origin]
            if np.isfinite(train).sum() == 0:
                continue
            point = np.maximum(
                model(train, config.horizon, config.seasonal_period), 0.0
            )
            calibration = _calibration_residuals(
                model,
                train,
                config.seasonal_period,
                config.calibration_window,
                max(2, min(config.min_train_size, 30)),
            )
            if calibration.size:
                offsets = np.quantile(calibration, [0.1, 0.5, 0.9])
            else:
                offsets = np.zeros(3, dtype=float)
            quantiles = np.maximum(point[:, None] + offsets[None, :], 0.0)
            quantiles = np.maximum.accumulate(quantiles, axis=1)
            actual = demand[origin : origin + config.horizon]
            forecast_dates = data.index[origin : origin + config.horizon]
            for step, date in enumerate(forecast_dates):
                forecast_rows.append(
                    {
                        "date": date,
                        "origin": data.index[origin],
                        "model": model_name,
                        "window_type": window_type,
                        "actual": actual[step],
                        "p10": quantiles[step, 0],
                        "p50": quantiles[step, 1],
                        "p90": quantiles[step, 2],
                    }
                )

            valid = np.isfinite(actual)
            if valid.any():
                summary = point_metrics(
                    actual[valid],
                    point[valid],
                    history=train,
                    seasonal_period=config.seasonal_period,
                )
                summary.update(
                    quantile_metrics(actual, pd.DataFrame(quantiles, columns=["p10", "p50", "p90"]))
                )
                metric_rows.append(
                    {
                        "model": model_name,
                        "window_type": window_type,
                        "origin": data.index[origin],
                        "n_scored": int(valid.sum()),
                        **summary,
                    }
                )
    return pd.DataFrame(forecast_rows), pd.DataFrame(metric_rows)
