import numpy as np
import pandas as pd

from .config import BANK_HOLIDAYS, FIRST_TARGET_DATE, LAGS

CALENDAR = [
    "tod1_sin", "tod1_cos", "tod2_sin", "tod2_cos", "dow_sin", "dow_cos",
    "doy_sin", "doy_cos", "is_weekend", "is_bank_holiday",
]
LAG_SLOT = [f"lag{lag}_same_slot" for lag in LAGS]
LAG_MEAN = [f"lag{lag}_day_mean" for lag in LAGS]
EXTRA = [
    "is_holiday_eve", "is_holiday_after", "is_christmas_period",
    "lag_slot_trend", "lag_slot_vs_mean", "lag_slot_mean",
]
FEATURES = CALENDAR + LAG_SLOT + LAG_MEAN
EXTENDED = FEATURES + EXTRA


def slot_lookup(df):
    wall = df.groupby("local_wall", as_index=False)["ND"].mean().sort_values("local_wall")
    return wall.rename(columns={"local_wall": "lag_wall", "ND": "value"})


def lagged_slot(df, lookup, lag):
    query = pd.DataFrame({"lag_wall": df["local_wall"] - pd.Timedelta(days=lag)})
    query["order"] = np.arange(len(query))
    merged = pd.merge_asof(query.sort_values("lag_wall"), lookup, on="lag_wall", direction="backward")
    return merged.sort_values("order")["value"].to_numpy()


def holiday_dates(df):
    years = set(df["SETTLEMENT_DATE"].dt.year)
    missing = years - set(BANK_HOLIDAYS)
    if missing:
        raise ValueError(f"Add England and Wales bank holidays to config.BANK_HOLIDAYS for {sorted(missing)}")
    return pd.DatetimeIndex(np.concatenate([BANK_HOLIDAYS[y] for y in sorted(years)]))


def calendar_features(df):
    holidays = holiday_dates(df)
    wall = df["local_wall"]
    tod = wall.dt.hour + wall.dt.minute / 60
    dow = wall.dt.day_of_week
    doy = wall.dt.day_of_year - 1
    holiday = df["SETTLEMENT_DATE"].isin(holidays)
    out = pd.DataFrame(index=df.index)
    out["tod1_sin"] = np.sin(2 * np.pi * tod / 24)
    out["tod1_cos"] = np.cos(2 * np.pi * tod / 24)
    out["tod2_sin"] = np.sin(4 * np.pi * tod / 24)
    out["tod2_cos"] = np.cos(4 * np.pi * tod / 24)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365)
    out["is_weekend"] = (dow >= 5).astype(int)
    out["is_bank_holiday"] = holiday.astype(int)
    return out


def build_dataset(df):
    lookup = slot_lookup(df)
    daily_mean = df.groupby("SETTLEMENT_DATE")["ND"].mean()

    frame = calendar_features(df)
    for lag in LAGS:
        frame[f"lag{lag}_same_slot"] = lagged_slot(df, lookup, lag)
        frame[f"lag{lag}_day_mean"] = (df["SETTLEMENT_DATE"] - pd.Timedelta(days=lag)).map(daily_mean).to_numpy()

    date = df["SETTLEMENT_DATE"]
    holidays = holiday_dates(df)
    holiday = date.isin(holidays)
    frame["is_holiday_eve"] = ((date + pd.Timedelta(days=1)).isin(holidays) & ~holiday).astype(int).to_numpy()
    frame["is_holiday_after"] = ((date - pd.Timedelta(days=1)).isin(holidays) & ~holiday).astype(int).to_numpy()
    frame["is_christmas_period"] = (date >= "2025-12-24").astype(int).to_numpy()
    frame["lag_slot_trend"] = frame["lag28_same_slot"] - frame["lag42_same_slot"]
    frame["lag_slot_vs_mean"] = frame["lag28_same_slot"] - frame["lag28_day_mean"]
    frame["lag_slot_mean"] = frame[LAG_SLOT].mean(axis=1)

    frame["date"] = df["SETTLEMENT_DATE"]
    frame["period"] = df["SETTLEMENT_PERIOD"]
    frame["clock"] = df["clock"]
    frame["local_wall"] = df["local_wall"]
    frame["ND"] = df["ND"]
    frame = frame[frame["date"] >= FIRST_TARGET_DATE].dropna(subset=EXTENDED)
    return frame.reset_index(drop=True)
