"""Prepare and validate the daily target series used by forecasting models."""

from __future__ import annotations

import pandas as pd


def prepare_daily_series(data: pd.DataFrame) -> pd.DataFrame:
    """Validate daily data and preserve stockout periods as unknown demand."""
    required = {"date", "demand", "stockout"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Input data is missing columns: {sorted(missing)}.")

    prepared = data.copy()
    prepared["date"] = pd.to_datetime(prepared["date"], errors="coerce")
    prepared["demand"] = pd.to_numeric(prepared["demand"], errors="coerce")
    if prepared["date"].isna().any():
        raise ValueError("Input contains invalid dates.")
    if prepared["date"].duplicated().any():
        raise ValueError("Input contains duplicate dates; aggregate them first.")

    prepared = prepared.sort_values("date").set_index("date")
    stockout_values = (
        prepared["stockout"].fillna(False).astype(str).str.strip().str.lower()
    )
    valid_stockout_values = {"true", "false", "1", "0", "yes", "no", "y", "n"}
    invalid_stockout_values = set(stockout_values).difference(valid_stockout_values)
    if invalid_stockout_values:
        raise ValueError(
            "Unrecognized stockout values: "
            f"{sorted(invalid_stockout_values)}."
        )
    prepared["stockout"] = stockout_values.isin({"true", "1", "yes", "y"})
    prepared.loc[prepared["stockout"], "demand"] = float("nan")
    if (prepared["demand"].dropna() < 0).any():
        raise ValueError("Demand must be non-negative.")

    expected_dates = pd.date_range(
        prepared.index.min(), prepared.index.max(), freq="D"
    )
    existing_dates = prepared.index
    prepared = prepared.reindex(expected_dates)
    prepared.index.name = "date"
    prepared["stockout"] = prepared["stockout"].fillna(False).astype(bool)
    prepared.loc[prepared["stockout"], "demand"] = float("nan")
    missing_calendar_dates = ~prepared.index.isin(existing_dates)
    prepared.loc[missing_calendar_dates, "demand"] = 0.0
    return prepared
