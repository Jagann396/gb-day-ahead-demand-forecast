import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIGURES

TEAL = "#0b7a6e"
RUST = "#b3622f"
INK = "#16282f"
GREY = "#8a949a"

plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": GREY,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.grid": True,
    "grid.color": "#e3e6e8",
    "figure.dpi": 110,
    "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=160)
    plt.close(fig)


def demand_histogram(hist):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(hist["bin_start_mw"] / 1000 + 1, hist["count"], width=1.8, color=TEAL)
    ax.set_xlabel("National Demand (GW)")
    ax.set_ylabel("Settlement periods per 2 GW bin")
    save(fig, "01_demand_histogram.png")


def daily_profile(profile):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(profile.index, profile["Weekdays"], color=TEAL, label="Weekdays")
    ax.plot(profile.index, profile["Weekends"], color=RUST, label="Weekends")
    ax.set_xticks(profile.index[::4])
    ax.set_xlabel("Local clock time")
    ax.set_ylabel("Mean National Demand (GW)")
    ax.legend(frameon=False)
    save(fig, "02_daily_profile.png")


def cv_by_month(table):
    fig, ax = plt.subplots(figsize=(8, 4))
    months = table.drop(columns="Mean").columns
    for name, colour in zip(table.index, [GREY, TEAL, RUST, INK]):
        ax.plot(months, table.loc[name, months], marker="o", label=name, color=colour)
    ax.set_ylabel("Validation MAE (MW)")
    ax.set_xlabel("Validation month")
    ax.legend(frameon=False)
    save(fig, "03_cv_mae_by_month.png")


def holdout_bars(holdout):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    order = holdout["method"]
    axes[0].barh(order, holdout["test_mae"], color=TEAL)
    axes[0].set_xlabel("Test MAE (MW)")
    axes[1].barh(order, holdout["test_r2"], color=RUST)
    axes[1].set_xlabel("Test R-squared")
    axes[1].set_yticklabels([])
    for ax in axes:
        ax.invert_yaxis()
    save(fig, "04_holdout_results.png")


def day_profile(day, title, name):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(day["clock"], day["actual"] / 1000, color=TEAL, label="Actual")
    ax.plot(day["clock"], day["forecast"] / 1000, color=RUST, label="Histogram boosting")
    ax.set_xticks(day["clock"].iloc[::4])
    ax.set_xlabel("Local clock time")
    ax.set_ylabel("National Demand (GW)")
    ax.set_title(title, color=INK)
    ax.legend(frameon=False)
    save(fig, name)


def predicted_vs_actual(boost):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(boost["actual"] / 1000, boost["forecast"] / 1000, s=4, alpha=0.35, color=TEAL)
    lims = [boost["actual"].min() / 1000, boost["actual"].max() / 1000]
    ax.plot(lims, lims, color=RUST)
    ax.set_xlabel("Actual (GW)")
    ax.set_ylabel("Forecast (GW)")
    save(fig, "06_predicted_vs_actual.png")


def peak_error_bars(regimes):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(regimes["subset"], regimes["signed_error"] / 1000, color=[RUST if v < 0 else TEAL for v in regimes["signed_error"]])
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.set_ylabel("Mean signed error (GW)")
    ax.tick_params(axis="x", rotation=15)
    save(fig, "07_error_by_regime.png")
