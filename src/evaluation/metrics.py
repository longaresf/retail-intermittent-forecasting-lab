"""Point and quantile forecast metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

QUANTILE_COLUMNS = {0.1: "p10", 0.5: "p50", 0.9: "p90"}


def _valid_pairs(actual: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Filter unknown actuals and non-finite forecasts from metric inputs."""
    y = np.asarray(actual, dtype=float)
    forecast = np.asarray(predicted, dtype=float)
    if y.shape != forecast.shape:
        raise ValueError("actual and predicted arrays must have matching shapes.")
    mask = np.isfinite(y) & np.isfinite(forecast)
    if not mask.any():
        raise ValueError("No valid actual/forecast pairs are available.")
    return y[mask], forecast[mask]


def point_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    history: np.ndarray | None = None,
    seasonal_period: int = 1,
) -> dict[str, float]:
    """Calculate MAE, RMSE, sMAPE, and MASE where defined."""
    y, forecast = _valid_pairs(actual, predicted)
    errors = y - forecast
    denominator = np.abs(y) + np.abs(forecast)
    smape_terms = np.divide(
        2.0 * np.abs(errors),
        denominator,
        out=np.zeros_like(errors),
        where=denominator != 0,
    )
    result = {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(np.square(errors)))),
        "sMAPE": float(np.mean(smape_terms) * 100.0),
    }

    if history is not None:
        train = np.asarray(history, dtype=float)
        if seasonal_period < 1:
            raise ValueError("seasonal_period must be positive.")
        if train.size > seasonal_period:
            seasonal_differences = train[seasonal_period:] - train[:-seasonal_period]
            valid_differences = seasonal_differences[
                np.isfinite(seasonal_differences)
            ]
        else:
            differences = np.diff(train)
            valid_differences = differences[np.isfinite(differences)]
        if valid_differences.size:
            scale = float(np.mean(np.abs(valid_differences)))
        else:
            scale = float("nan")
        result["MASE"] = (
            float(np.mean(np.abs(errors)) / scale)
            if np.isfinite(scale) and scale > 0
            else float("nan")
        )
    return result


def quantile_metrics(
    actual: np.ndarray,
    quantile_forecasts: pd.DataFrame,
) -> dict[str, float]:
    """Calculate mean pinball loss and empirical p10-p90 interval coverage."""
    if len(actual) != len(quantile_forecasts):
        raise ValueError("actual and quantile forecasts must have equal lengths.")
    y = np.asarray(actual, dtype=float)
    forecasts = quantile_forecasts.loc[:, ["p10", "p50", "p90"]].to_numpy(
        dtype=float
    )
    mask = np.isfinite(y) & np.isfinite(forecasts).all(axis=1)
    if not mask.any():
        raise ValueError("No valid actual/quantile forecast rows are available.")

    y = y[mask]
    forecasts = forecasts[mask]
    pinball: list[float] = []
    for index, quantile in enumerate((0.1, 0.5, 0.9)):
        residual = y - forecasts[:, index]
        pinball.append(
            float(np.mean(np.maximum(quantile * residual, (quantile - 1) * residual)))
        )
    covered = (y >= forecasts[:, 0]) & (y <= forecasts[:, 2])
    return {
        "PinballLoss": float(np.mean(pinball)),
        "Coverage80": float(np.mean(covered)),
    }
