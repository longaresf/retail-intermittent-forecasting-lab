"""Central configuration for the local retail forecasting project."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


@dataclass(frozen=True)
class ForecastConfig:
    """Parameters shared by the local backtest and example pipeline."""

    horizon: int = 14
    min_train_size: int = 120
    step_size: int = 14
    rolling_window: int = 180
    seasonal_period: int = 7
    calibration_window: int = 90
    random_seed: int = 42


DEFAULT_CONFIG = ForecastConfig()
