"""Save local diagnostic charts for forecasts and backtest metrics."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_demand(data: pd.DataFrame, output_path: Path) -> None:
    """Save a daily demand chart, marking stockout days separately."""
    fig, axis = plt.subplots(figsize=(12, 4))
    axis.plot(data.index, data["demand"], color="steelblue", linewidth=0.8)
    if "stockout" in data.columns:
        stockouts = data["stockout"].astype(bool)
        axis.scatter(
            data.index[stockouts],
            [0] * int(stockouts.sum()),
            color="darkorange",
            marker="x",
            label="Stockout: demand unknown",
        )
        if stockouts.any():
            axis.legend()
    axis.set(title="Daily demand (unknown stockout days are marked)", ylabel="Units")
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def plot_forecasts(forecasts: pd.DataFrame, output_path: Path) -> None:
    """Save the latest-origin forecast and empirical quantile intervals."""
    if forecasts.empty:
        raise ValueError("No forecasts are available to plot.")
    latest = forecasts["origin"].max()
    selected = forecasts[forecasts["origin"] == latest]
    fig, axis = plt.subplots(figsize=(12, 5))
    for (window_type, model_name), group in selected.groupby(
        ["window_type", "model"]
    ):
        group = group.sort_values("date")
        label = f"{model_name} ({window_type})"
        axis.plot(group["date"], group["p50"], label=label)
        if model_name == "sba" and window_type == "expanding":
            axis.fill_between(
                group["date"],
                group["p10"].to_numpy(dtype=float),
                group["p90"].to_numpy(dtype=float),
                alpha=0.18,
                label="SBA expanding p10-p90",
            )
    axis.set(title=f"Forecasts from origin {latest.date()}", ylabel="Units")
    axis.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
