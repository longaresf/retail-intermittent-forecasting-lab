"""Load retail transactions or create a deterministic demonstration series."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)
DATE_COLUMN_CANDIDATES = ("InvoiceDate", "date", "Date", "timestamp")
SKU_COLUMN_CANDIDATES = ("StockCode", "sku", "SKU", "item_id")
QUANTITY_COLUMN_CANDIDATES = ("Quantity", "quantity", "sales", "demand")
STOCKOUT_COLUMN_CANDIDATES = ("stockout", "is_stockout", "stockout_flag")


def generate_synthetic_series(
    n_days: int = 730,
    seed: int = 42,
) -> pd.DataFrame:
    """Return reproducible intermittent demand, including simulated stockouts.

    Demand on stockout days is unknown (`NaN`); observed sales remain zero on
    those days. The two columns are intentionally kept distinct.
    """
    if n_days < 2:
        raise ValueError("n_days must be at least 2.")

    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n_days, freq="D")
    weekday_factor = np.where(dates.day_of_week < 5, 1.0, 0.65)
    occurs = rng.random(n_days) < 0.28
    latent_demand = occurs * rng.integers(1, 13, size=n_days) * weekday_factor
    latent_demand = np.round(latent_demand).astype(float)
    stockout = rng.random(n_days) < 0.035
    observed_demand = latent_demand.copy()
    observed_demand[stockout] = np.nan
    observed_sales = latent_demand.copy()
    observed_sales[stockout] = 0.0

    return pd.DataFrame(
        {
            "date": dates,
            "demand": observed_demand,
            "sales": observed_sales,
            "stockout": stockout,
        }
    )


def _find_column(
    columns: pd.Index,
    candidates: tuple[str, ...],
    required_name: str,
) -> str:
    """Find a source column using case-insensitive candidate names."""
    normalized = {str(column).strip().lower(): str(column) for column in columns}
    for candidate in candidates:
        if candidate.lower() in normalized:
            return normalized[candidate.lower()]
    raise ValueError(
        f"Retail CSV is missing the {required_name} column. "
        f"Expected one of: {', '.join(candidates)}."
    )


def load_retail_csv(path: Path) -> pd.DataFrame:
    """Aggregate a transaction CSV to daily demand for its most active SKU.

    Negative quantities and cancelled invoices are excluded. Since common
    retail transaction datasets do not record inventory availability, a
    transaction-free date is treated as zero sales, not asserted to be a
    stockout. If an explicit stockout column exists, those dates are censored
    as unknown demand.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Retail CSV not found: {path}")

    transactions = pd.read_csv(path, low_memory=False)
    date_column = _find_column(
        transactions.columns, DATE_COLUMN_CANDIDATES, "invoice date"
    )
    sku_column = _find_column(
        transactions.columns, SKU_COLUMN_CANDIDATES, "SKU"
    )
    quantity_column = _find_column(
        transactions.columns, QUANTITY_COLUMN_CANDIDATES, "quantity"
    )
    stockout_column = next(
        (
            str(column)
            for column in transactions.columns
            if str(column).strip().lower()
            in {name.lower() for name in STOCKOUT_COLUMN_CANDIDATES}
        ),
        None,
    )

    transactions[date_column] = pd.to_datetime(
        transactions[date_column], errors="coerce"
    )
    transactions[quantity_column] = pd.to_numeric(
        transactions[quantity_column], errors="coerce"
    )
    transactions = transactions.dropna(
        subset=[date_column, sku_column, quantity_column]
    )
    if "Invoice" in transactions.columns:
        transactions = transactions[
            ~transactions["Invoice"].astype(str).str.startswith("C")
        ]
    transactions["_date"] = transactions[date_column].dt.floor("D")
    positive_sales = transactions[transactions[quantity_column] > 0]
    if positive_sales.empty:
        raise ValueError("Retail CSV contains no valid positive sales.")

    sku_totals = positive_sales.groupby(sku_column)[quantity_column].sum()
    selected_sku = sku_totals.idxmax()
    selected_all = transactions[transactions[sku_column] == selected_sku]
    selected = selected_all[selected_all[quantity_column] > 0]
    daily_sales = selected.groupby("_date")[quantity_column].sum()
    calendar = pd.date_range(
        daily_sales.index.min(), daily_sales.index.max(), freq="D"
    )
    daily = daily_sales.reindex(calendar, fill_value=0.0).rename("sales")
    result = pd.DataFrame({"date": calendar, "sales": daily.to_numpy()})
    result["stockout"] = False

    if stockout_column is not None:
        flags = selected_all.assign(
            _stockout=selected_all[stockout_column]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin(("1", "true", "yes", "y"))
        ).groupby("_date")["_stockout"].any()
        result["stockout"] = (
            flags.reindex(calendar, fill_value=False).to_numpy(dtype=bool)
        )

    result["demand"] = result["sales"].astype(float)
    result.loc[result["stockout"], "demand"] = np.nan
    result["sku"] = str(selected_sku)
    LOGGER.info(
        "Loaded %d daily observations for SKU %s from %s.",
        len(result),
        selected_sku,
        path,
    )
    return result


def load_or_generate(raw_data_dir: Path, seed: int = 42) -> pd.DataFrame:
    """Load the first CSV in the raw directory, or log and use synthetic data."""
    raw_data_dir.mkdir(parents=True, exist_ok=True)
    csv_files = sorted(raw_data_dir.glob("*.csv"))
    if not csv_files:
        LOGGER.warning(
            "No CSV found in %s; using deterministic synthetic data "
            "(seed=%d). Place a retail CSV there to use real data.",
            raw_data_dir,
            seed,
        )
        return generate_synthetic_series(seed=seed)
    if len(csv_files) > 1:
        LOGGER.warning(
            "Multiple CSV files found; using the first alphabetically: %s",
            csv_files[0].name,
        )
    return load_retail_csv(csv_files[0])
