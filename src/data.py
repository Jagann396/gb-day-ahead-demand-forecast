import pandas as pd

from .config import DEMAND_CSV, TIMEZONE


def load_demand():
    raw = pd.read_csv(DEMAND_CSV)
    raw["SETTLEMENT_DATE"] = pd.to_datetime(raw["SETTLEMENT_DATE"])
    midnight = raw["SETTLEMENT_DATE"].dt.tz_localize(TIMEZONE).dt.tz_convert("UTC")
    raw["utc"] = midnight + pd.to_timedelta((raw["SETTLEMENT_PERIOD"] - 1) * 30, unit="min")
    local = raw["utc"].dt.tz_convert(TIMEZONE)
    raw["local_wall"] = local.dt.tz_localize(None)
    raw["clock"] = local.dt.strftime("%H:%M")
    return raw.sort_values(["SETTLEMENT_DATE", "SETTLEMENT_PERIOD"]).reset_index(drop=True)


def audit(df):
    periods = df.groupby("SETTLEMENT_DATE")["SETTLEMENT_PERIOD"].nunique()
    utc_gaps = df.sort_values("utc")["utc"].diff().dropna()
    rows = [
        ("Half-hourly records", len(df)),
        ("Fields in source CSV", int(pd.read_csv(DEMAND_CSV, nrows=0).shape[1])),
        ("Missing ND values", int(df["ND"].isna().sum())),
        ("Duplicate settlement keys", int(df.duplicated(["SETTLEMENT_DATE", "SETTLEMENT_PERIOD"]).sum())),
        ("Non-positive ND values", int((df["ND"] <= 0).sum())),
        ("UTC gaps other than 30 minutes", int((utc_gaps != pd.Timedelta(minutes=30)).sum())),
        ("Periods on 30 March 2025", int(periods.loc["2025-03-30"])),
        ("Periods on 26 October 2025", int(periods.loc["2025-10-26"])),
    ]
    return pd.DataFrame(rows, columns=["check", "value"])
