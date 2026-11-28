"""Run the local retail intermittent-demand forecasting example."""

from __future__ import annotations

import logging

import pandas as pd

from src.config import DEFAULT_CONFIG, OUTPUT_DIR, RAW_DATA_DIR
from src.data.features import prepare_daily_series
from src.data.ingestion import load_or_generate
from src.evaluation.backtesting import backtest
from src.viz.plots import plot_demand, plot_forecasts


def main() -> None:
    """Load data, backtest all methods, and save local outputs."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_data = load_or_generate(RAW_DATA_DIR, DEFAULT_CONFIG.random_seed)
    data = prepare_daily_series(raw_data)
    plot_demand(data, OUTPUT_DIR / "daily_demand.png")

    all_forecasts: list[pd.DataFrame] = []
    all_metrics: list[pd.DataFrame] = []
    for window_type in ("expanding", "rolling"):
        forecasts, metrics = backtest(data, DEFAULT_CONFIG, window_type)
        if not forecasts.empty:
            all_forecasts.append(forecasts)
            all_metrics.append(metrics)

    if not all_forecasts:
        raise RuntimeError(
            "Not enough usable daily observations for backtesting. "
            "Use a longer series or reduce min_train_size/horizon."
        )
    if not all_metrics or all(metrics.empty for metrics in all_metrics):
        raise RuntimeError(
            "No non-stockout observations were available for evaluation."
        )

    forecasts = pd.concat(all_forecasts, ignore_index=True)
    metrics = pd.concat(all_metrics, ignore_index=True)
    forecasts.to_csv(OUTPUT_DIR / "backtest_forecasts.csv", index=False)
    metrics.to_csv(OUTPUT_DIR / "backtest_metrics.csv", index=False)
    plot_forecasts(forecasts, OUTPUT_DIR / "forecast_intervals.png")

    ranking = (
        metrics.groupby(["window_type", "model"], as_index=False)
        .agg(
            MAE=("MAE", "mean"),
            RMSE=("RMSE", "mean"),
            sMAPE=("sMAPE", "mean"),
            MASE=("MASE", "mean"),
            PinballLoss=("PinballLoss", "mean"),
            Coverage80=("Coverage80", "mean"),
        )
        .sort_values(["window_type", "MAE"])
    )
    ranking.to_csv(OUTPUT_DIR / "model_summary.csv", index=False)
    print("Mean backtest metrics by window and model:")
    print(ranking.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"\nOutputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
