"""Focused tests for intermittent demand handling and temporal evaluation."""

import numpy as np
import pandas as pd
import pytest

from src.config import ForecastConfig
from src.data.features import prepare_daily_series
from src.data.ingestion import (
    generate_synthetic_series,
    load_or_generate,
    load_retail_csv,
)
from src.evaluation.backtesting import backtest
from src.evaluation.metrics import point_metrics, quantile_metrics
from src.models.baselines import temporal_aggregation
from src.models.intermittent import croston, sba, tsb


def test_stockout_is_unknown_and_regular_zero_is_preserved() -> None:
    data = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=3, freq="D"),
            "demand": [0.0, 0.0, 5.0],
            "stockout": [False, True, False],
        }
    )

    result = prepare_daily_series(data)

    assert result.loc["2024-01-01", "demand"] == 0.0
    assert np.isnan(result.loc["2024-01-02", "demand"])
    assert bool(result.loc["2024-01-02", "stockout"])


def test_missing_calendar_day_is_zero_but_explicit_unknown_stays_unknown() -> None:
    data = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-04"]),
            "demand": [2.0, np.nan, 4.0],
            "stockout": ["false", "false", "false"],
        }
    )

    result = prepare_daily_series(data)

    assert result.loc["2024-01-02", "demand"] == 0.0
    assert np.isnan(result.loc["2024-01-03", "demand"])


def test_synthetic_series_is_reproducible_and_separates_stockout_sales() -> None:
    first = generate_synthetic_series(n_days=400, seed=7)
    second = generate_synthetic_series(n_days=400, seed=7)

    pd.testing.assert_frame_equal(first, second)
    stockouts = first["stockout"]
    assert stockouts.any()
    assert first.loc[stockouts, "sales"].eq(0.0).all()
    assert first.loc[stockouts, "demand"].isna().all()


def test_missing_csv_uses_seeded_fallback_and_invalid_csv_fails(tmp_path) -> None:
    fallback = load_or_generate(tmp_path, seed=19)
    expected = generate_synthetic_series(seed=19)
    pd.testing.assert_frame_equal(fallback, expected)

    transactions = pd.DataFrame(
        {
            "InvoiceDate": [
                "2024-01-01",
                "2024-01-02",
                "2024-01-03",
            ],
            "StockCode": ["A", "A", "A"],
            "Quantity": [2, 0, 3],
            "Invoice": ["1", "2", "3"],
            "stockout": [False, True, False],
        }
    )
    retail_csv = tmp_path / "retail.csv"
    transactions.to_csv(retail_csv, index=False)
    loaded = load_retail_csv(retail_csv)
    assert loaded["demand"].iloc[0] == 2.0
    assert np.isnan(loaded["demand"].iloc[1])
    assert loaded["sales"].iloc[1] == 0.0
    assert bool(loaded["stockout"].iloc[1])

    invalid_csv = tmp_path / "invalid.csv"
    invalid_csv.write_text("unexpected_column\n1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invoice date"):
        load_retail_csv(invalid_csv)


@pytest.mark.parametrize("model", [croston, sba, tsb])
def test_intermittent_models_return_nonnegative_forecasts(model) -> None:
    forecast = model(np.array([0.0, 0.0, 4.0, 0.0, 0.0, 6.0]), 3)

    assert forecast.shape == (3,)
    assert np.isfinite(forecast).all()
    assert (forecast >= 0).all()


def test_croston_family_handles_all_zero_demand() -> None:
    history = np.zeros(20)

    assert np.array_equal(croston(history, 2), np.zeros(2))
    assert np.array_equal(sba(history, 2), np.zeros(2))
    assert np.array_equal(tsb(history, 2), np.zeros(2))


def test_unknown_stockout_days_do_not_count_as_zero_demand() -> None:
    history = np.array([np.nan, np.nan, 4.0])

    assert croston(history, 1)[0] == pytest.approx(4.0)
    assert tsb(history, 1)[0] == pytest.approx(4.0)
    assert temporal_aggregation(history, 1, aggregation_period=3, buckets=1)[0] == pytest.approx(4.0)


def test_metrics_handle_zero_denominators_and_quantile_coverage() -> None:
    point = point_metrics(np.array([0.0, 2.0]), np.array([0.0, 1.0]))
    quantiles = pd.DataFrame(
        {"p10": [0.0, 0.5], "p50": [0.0, 1.0], "p90": [1.0, 3.0]}
    )
    probabilistic = quantile_metrics(np.array([0.0, 2.0]), quantiles)

    assert point["sMAPE"] == pytest.approx(100.0 / 3.0)
    assert point["MAE"] == pytest.approx(0.5)
    assert probabilistic["Coverage80"] == 1.0
    assert probabilistic["PinballLoss"] >= 0.0


def test_backtest_is_chronological_and_ignores_future_values() -> None:
    index = pd.date_range("2024-01-01", periods=80, freq="D")
    demand = np.tile([0.0, 0.0, 3.0, 0.0], 20)
    data = pd.DataFrame({"demand": demand}, index=index)
    config = ForecastConfig(
        horizon=4,
        min_train_size=40,
        step_size=8,
        rolling_window=24,
        seasonal_period=7,
        calibration_window=20,
    )
    original, _ = backtest(data, config, model_names=("naive",))

    changed = data.copy()
    changed.iloc[60:] = 9999.0
    altered, _ = backtest(changed, config, model_names=("naive",))

    first_fold_original = original[original["origin"] == index[40]]
    first_fold_altered = altered[altered["origin"] == index[40]]
    assert first_fold_original["p50"].to_numpy() == pytest.approx(
        first_fold_altered["p50"].to_numpy()
    )
    assert (original["date"] >= original["origin"]).all()
    assert (original["date"] < original["origin"] + pd.Timedelta(days=4)).all()
