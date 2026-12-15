from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEMAND_CSV = ROOT / "data" / "demanddata_2025.csv"
NESO_FORECAST_CSV = ROOT / "data" / "neso_day_ahead_forecast_performance.csv"
OUT = ROOT / "outputs"
FIGURES = OUT / "figures"
TABLES = OUT / "tables"

SEED = 7003
TARGET = "ND"
TIMEZONE = "Europe/London"
LAGS = (28, 35, 42)
FIRST_TARGET_DATE = pd.Timestamp("2025-02-12")
HOLDOUT_START = pd.Timestamp("2025-10-01")
GAP_DAYS = 28
VALIDATION_MONTHS = (4, 5, 6, 7, 8)
EDA_END = pd.Timestamp("2025-09-30")

BANK_HOLIDAYS = {
    2025: pd.to_datetime([
        "2025-01-01", "2025-04-18", "2025-04-21", "2025-05-05", "2025-05-26",
        "2025-08-25", "2025-12-25", "2025-12-26",
    ]),
}

for folder in (FIGURES, TABLES):
    folder.mkdir(parents=True, exist_ok=True)
