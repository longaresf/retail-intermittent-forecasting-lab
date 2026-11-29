# Retail Intermittent Forecasting Lab

![Retail Intermittent Forecasting Lab Banner](docs/banner.png)

## Business Impact and Problem Solved

Retailers and supply-chain teams frequently struggle to forecast slow-moving,
lumpy, or erratic SKUs where demand is dominated by zero-sale days. Standard
time-series baselines can over-forecast after sporadic spikes or fail to
distinguish true zero demand from stockout-censored periods, leading to excess
holding costs or recurring stockouts.

**Retail Intermittent Forecasting Lab** provides a reproducible,
leakage-aware evaluation framework. It benchmarks classical baselines against
specialized intermittent-demand models (**Croston**, **SBA**, and **TSB**),
produces empirical prediction quantiles (**p10 / p50 / p90**), and evaluates
point and probabilistic accuracy with strict walk-forward backtesting.

> **Scope:** This project is an offline, local experimentation and
> decision-support lab for inventory and demand-planning analytics. It is not
> intended as a production serving pipeline. Without an external CSV, it uses
> deterministic synthetic data (seed 42), not corporate or customer records.

## System Architecture

```text
data/raw/*.csv (or deterministic seed=42 fallback)
       |
       v
src/data/ingestion.py
       -> Schema validation, cancelled-order filtering, top-SKU selection
       |
       v
src/data/features.py
       -> Continuous daily calendar and explicit stockout censoring (NaN)
       |
       v
src/evaluation/backtesting.py
       -> Expanding and rolling-window walk-forward origins (t < origin)
       |-> src/models/baselines.py
       |      Naive, Seasonal Naive, Moving Average, Temporal Aggregation
       |-> src/models/intermittent.py
              Croston, SBA, TSB
       |
       v
src/evaluation/metrics.py and src/viz/plots.py
       -> outputs/ (CSV summaries and diagnostic plots)
```

## Modeling Approach

### Intermittent-Demand Models

- **Croston** separately smooths non-zero demand size and the interval between
  demand events.
- **SBA (Syntetos-Boylan Approximation)** applies the `1 - alpha/2` bias
  correction to Croston's estimate.
- **TSB (Teunter-Syntetos-Babai)** updates the probability of demand
  occurrence every period, allowing it to decay during extended zero-demand
  streaks.

### Zero Demand and Stockouts

Zero-transaction days are retained as zero demand. Explicit stockout dates
(`stockout`, `is_stockout`, or `stockout_flag`) are treated as censored and
unknown (`NaN`), rather than as zero demand. Unknown stockout periods are
excluded from model updates and evaluation metrics.

### Leakage-Free Backtesting and Quantiles

The backtesting module supports expanding and 180-day rolling windows. Each
model fit and each residual used for quantile calibration is based only on
observations before that forecast origin. Empirical residual quantiles produce
p10, p50, and p90 forecasts.

Evaluation includes **MAE**, **RMSE**, **sMAPE**, **MASE**, **Pinball Loss**,
and empirical **Coverage80**. Quantiles are kept non-negative and ordered
(`p10 <= p50 <= p90`).

## Quick Start

Requires Python 3.10 or later.

### Linux, WSL, and macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
python -m pytest -q
```

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
python -m pytest -q
```

The pipeline writes these files to `outputs/`:

- `backtest_forecasts.csv`
- `backtest_metrics.csv`
- `model_summary.csv`
- `daily_demand.png`
- `forecast_intervals.png`

## Optional Kaggle Dataset

Download a retail transaction CSV (for example, Online Retail II from Kaggle)
and place it in `data/raw/`, such as `data/raw/online_retail_II.csv`. Then run
`python main.py`.

The ingestion pipeline recognizes common transaction columns such as
`InvoiceDate`, `StockCode`, and `Quantity`. It filters cancellations and
negative quantities, selects the highest-volume SKU, and aggregates it to
daily frequency. If a recognized stockout column is present, those dates are
censored as unknown demand. If no CSV exists, the pipeline logs a warning and
uses the seeded synthetic fallback. A CSV with an invalid schema raises an
explicit error.

## Data Contracts

| File | Purpose | Key columns |
|---|---|---|
| `data/raw/*.csv` | Optional transaction input | `InvoiceDate`, `StockCode`, `Quantity`; optional stockout flag |
| `outputs/backtest_forecasts.csv` | Forecasts by origin and target date | `date`, `origin`, `model`, `window_type`, `actual`, `p10`, `p50`, `p90` |
| `outputs/backtest_metrics.csv` | Metrics by model and forecast origin | `model`, `window_type`, `origin`, `n_scored`, `MAE`, `RMSE`, `sMAPE`, `MASE`, `PinballLoss`, `Coverage80` |
| `outputs/model_summary.csv` | Mean benchmark metrics by model and window | `window_type`, `model`, `MAE`, `RMSE`, `sMAPE`, `MASE`, `PinballLoss`, `Coverage80` |

## Testing and Quality

The test suite in `tests/test_forecasting.py` covers temporal leakage,
zero-demand and stockout handling, fallback data generation, intermittent
model behavior, and point and quantile metrics. Backtest forecasts enforce
non-negative, ordered quantiles.

## Author

**Francisco Longares** — Data Scientist & AI Solutions Developer — longaresf
