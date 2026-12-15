import pandas as pd

from .config import GAP_DAYS, HOLDOUT_START, VALIDATION_MONTHS


def monthly_folds(dates):
    folds = []
    for month in VALIDATION_MONTHS:
        start = pd.Timestamp(2025, month, 1)
        end = start + pd.offsets.MonthBegin(1)
        train_end = start - pd.Timedelta(days=GAP_DAYS)
        train = dates.index[dates < train_end].to_numpy()
        valid = dates.index[(dates >= start) & (dates < end)].to_numpy()
        folds.append((train, valid))
    return folds


def holdout_split(dates):
    train_end = HOLDOUT_START - pd.Timedelta(days=GAP_DAYS)
    train = dates.index[dates < train_end].to_numpy()
    test = dates.index[dates >= HOLDOUT_START].to_numpy()
    return train, test
