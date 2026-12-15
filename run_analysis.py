import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV

from src import plots
from src.config import EDA_END, SEED, NESO_FORECAST_CSV, TABLES, TARGET
from src.data import audit, load_demand
from src.features import EXTENDED, FEATURES, build_dataset
from src.models import candidates, residual_candidates
from src.validation import holdout_split, monthly_folds

MONTH_NAMES = {4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug"}


def scores(y_true, y_pred):
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": r2_score(y_true, y_pred),
    }


def baseline_by_fold(data, folds):
    column = "lag28_same_slot"
    return [mean_absolute_error(data.loc[v, TARGET], data.loc[v, column]) for _, v in folds]


def residual_stage(data, folds, train_idx, test_idx):
    X, y = data[EXTENDED], data[TARGET]
    fold_preds, test_preds, chosen, rows = {}, {}, {}, []
    for name, (estimator, grid) in residual_candidates().items():
        search = GridSearchCV(estimator, grid, cv=folds, scoring="neg_mean_absolute_error",
                              n_jobs=-1, refit=False).fit(X, y)
        results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
        params = results.iloc[0]["params"]
        chosen[name] = {k.replace("model__", "", 1): v for k, v in params.items()}
        fold_preds[name] = [
            clone(estimator).set_params(**params).fit(X.loc[t], y.loc[t]).predict(X.loc[v])
            for t, v in folds
        ]
        test_preds[name] = clone(estimator).set_params(**params).fit(
            X.loc[train_idx], y.loc[train_idx]).predict(X.loc[test_idx])

    names = list(fold_preds)
    fold_preds["Blend of three"] = [np.mean([fold_preds[n][i] for n in names], axis=0) for i in range(len(folds))]
    test_preds["Blend of three"] = np.mean([test_preds[n] for n in names], axis=0)
    for name in fold_preds:
        maes = [mean_absolute_error(y.loc[v], p) for (_, v), p in zip(folds, fold_preds[name])]
        rows.append({
            "method": name,
            **{MONTH_NAMES[m]: mae for m, mae in zip(MONTH_NAMES, maes)},
            "cv_mae": float(np.mean(maes)),
            **{f"test_{k}": v for k, v in scores(y.loc[test_idx], test_preds[name]).items()},
        })
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / "residual_models_results.csv", index=False)
    return table, test_preds, chosen


def cv_metric_table(data, folds, best):
    X, y = data[FEATURES], data[TARGET]
    predictions = {"28-day baseline": [data.loc[v, "lag28_same_slot"].to_numpy() for _, v in folds]}
    for name, (pipeline, _) in candidates().items():
        predictions[name] = [
            clone(pipeline).set_params(**best[name]).fit(X.loc[t], y.loc[t]).predict(X.loc[v])
            for t, v in folds
        ]
    rows = []
    for name, fold_preds in predictions.items():
        per_fold = [scores(y.loc[v], p) for (_, v), p in zip(folds, fold_preds)]
        rows.append({"method": name, **{f"cv_{k}": np.mean([f[k] for f in per_fold]) for k in ("mae", "rmse", "r2")}})
    return pd.DataFrame(rows)


def ridge_grid_sensitivity(data, folds, train_idx, test_idx):
    X, y = data[FEATURES], data[TARGET]
    pipeline, _ = candidates()["Ridge"]
    grid = {"model__alpha": [0.1, 10.0, 100.0, 1000.0, 10000.0],
            "select__n_features_to_select": [10, 14, 16]}
    search = GridSearchCV(pipeline, grid, cv=folds, scoring="neg_mean_absolute_error",
                          n_jobs=-1, refit=False).fit(X, y)
    top = pd.DataFrame(search.cv_results_).sort_values("rank_test_score").iloc[0]
    model = clone(pipeline).set_params(**top["params"]).fit(X.loc[train_idx], y.loc[train_idx])
    row = {
        "alpha": top["params"]["model__alpha"],
        "n_features": top["params"]["select__n_features_to_select"],
        "cv_mae": -top["mean_test_score"],
        **{f"test_{k}": v for k, v in scores(y.loc[test_idx], model.predict(X.loc[test_idx])).items()},
    }
    table = pd.DataFrame([row])
    table.to_csv(TABLES / "ridge_grid_sensitivity.csv", index=False)
    return table


def block_bootstrap(boost, replicates=2000, block_days=7):
    rng = np.random.default_rng(SEED)
    days = np.sort(boost["date"].unique())
    block_of_day = {d: i // block_days for i, d in enumerate(days)}
    blocks = boost["date"].map(block_of_day).to_numpy()
    n_blocks = blocks.max() + 1
    gain = (boost["forecast"] - boost["actual"]).abs() - (boost["baseline"] - boost["actual"]).abs()
    sums = np.array([gain.to_numpy()[blocks == b].sum() for b in range(n_blocks)])
    sizes = np.array([(blocks == b).sum() for b in range(n_blocks)])
    draws = rng.integers(0, n_blocks, size=(replicates, n_blocks))
    diffs = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return np.percentile(diffs, [2.5, 97.5])


def explore(raw):
    sub = raw[raw["SETTLEMENT_DATE"] <= EDA_END].copy()
    nd = sub["ND"]
    q1, q3 = nd.quantile([0.25, 0.75])
    iqr = q3 - q1
    peak = sub.loc[nd.idxmax()]
    wall = sub["local_wall"]
    weekend = wall.dt.day_of_week >= 5
    profile = (sub.assign(weekend=weekend)
               .groupby(["clock", "weekend"])["ND"].mean().unstack() / 1000)
    profile.columns = ["Weekdays", "Weekends"]
    profile.to_csv(TABLES / "profile_weekday_weekend.csv")

    bins = np.arange(12000, 48000, 2000)
    counts, _ = np.histogram(nd, bins=bins)
    pd.DataFrame({"bin_start_mw": bins[:-1], "count": counts}).to_csv(
        TABLES / "demand_histogram.csv", index=False)

    monthly = sub.groupby(sub["SETTLEMENT_DATE"].dt.month)["ND"].mean() / 1000
    same_slot_week_ago = sub.set_index("local_wall")["ND"]
    shifted = same_slot_week_ago.reindex(same_slot_week_ago.index - pd.Timedelta(days=7)).to_numpy()
    valid = ~np.isnan(shifted)
    summary = {
        "observations": int(len(sub)),
        "min_gw": nd.min() / 1000,
        "max_gw": nd.max() / 1000,
        "median_gw": nd.median() / 1000,
        "q1_gw": q1 / 1000,
        "q3_gw": q3 / 1000,
        "iqr_outliers": int(((nd < q1 - 1.5 * iqr) | (nd > q3 + 1.5 * iqr)).sum()),
        "max_at": f"{peak['clock']} on {peak['SETTLEMENT_DATE']:%d %B}",
        "weekday_0800_gw": profile.loc["08:00", "Weekdays"],
        "weekend_0800_gw": profile.loc["08:00", "Weekends"],
        "january_mean_gw": monthly.loc[1],
        "may_mean_gw": monthly.loc[5],
        "lag7_pearson": float(np.corrcoef(sub["ND"].to_numpy()[valid], shifted[valid])[0, 1]),
    }
    (TABLES / "eda_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


def main():
    raw = load_demand()
    audit(raw).to_csv(TABLES / "data_audit.csv", index=False)
    eda = explore(raw)

    data = build_dataset(raw)
    X, y = data[FEATURES], data[TARGET]
    folds = monthly_folds(data["date"])
    train_idx, test_idx = holdout_split(data["date"])
    X_train, y_train = X.loc[train_idx], y.loc[train_idx]
    X_test, y_test = X.loc[test_idx], y.loc[test_idx]

    cv_rows = {"28-day baseline": baseline_by_fold(data, folds)}
    grid_rows, best = [], {}
    for name, (pipeline, grid) in candidates().items():
        search = GridSearchCV(pipeline, grid, cv=folds, scoring="neg_mean_absolute_error",
                              n_jobs=-1, refit=False)
        search.fit(X, y)
        results = pd.DataFrame(search.cv_results_)
        results["model"] = name
        grid_rows.append(results[["model", "params", "mean_test_score"]]
                         .assign(mean_mae=lambda d: -d["mean_test_score"]).drop(columns="mean_test_score"))
        top = results.sort_values("rank_test_score").iloc[0]
        best[name] = top["params"]
        cv_rows[name] = [-top[f"split{i}_test_score"] for i in range(len(folds))]

    grid_all = pd.concat(grid_rows)
    boost_grid = grid_all[grid_all["model"] == "Histogram boosting"].copy()
    boost_grid["n_features"] = boost_grid["params"].map(lambda p: p["select__n_features_to_select"])
    all_features = boost_grid[boost_grid["n_features"] == 16]["mean_mae"].min()
    rfe_gain = (all_features - boost_grid["mean_mae"].min()) / all_features * 100

    cv_table = pd.DataFrame(cv_rows, index=[MONTH_NAMES[m] for m in MONTH_NAMES]).T
    cv_table["Mean"] = cv_table.mean(axis=1)
    cv_table.round(0).to_csv(TABLES / "cv_mae_by_month.csv")
    cv_metric_table(data, folds, best).to_csv(TABLES / "cv_metrics_summary.csv", index=False)
    grid_all.to_csv(TABLES / "grid_search_results.csv", index=False)

    holdout_rows, predictions = [], {"28-day baseline": data.loc[test_idx, "lag28_same_slot"].to_numpy()}
    selected_rows = []
    for name, (pipeline, _) in candidates().items():
        model = clone(pipeline).set_params(**best[name]).fit(X_train, y_train)
        predictions[name] = model.predict(X_test)
        keep = model.named_steps["select"].support_
        selected_rows.append({"model": name, "n_selected": int(keep.sum()),
                              "selected": ", ".join(np.array(FEATURES)[keep]),
                              "dropped": ", ".join(np.array(FEATURES)[~keep])})
    pd.DataFrame(selected_rows).to_csv(TABLES / "rfe_selected_features.csv", index=False)
    for name, pred in predictions.items():
        holdout_rows.append({
            "method": name,
            "cv_mae": cv_table.loc[name, "Mean"],
            **{f"test_{k}": v for k, v in scores(y_test, pred).items()},
        })
    holdout = pd.DataFrame(holdout_rows)
    holdout.to_csv(TABLES / "holdout_results.csv", index=False)

    best_by_cv = holdout.loc[holdout.loc[holdout["method"] != "28-day baseline", "cv_mae"].idxmin(), "method"]
    boost = pd.DataFrame({
        "date": data.loc[test_idx, "date"].to_numpy(),
        "clock": data.loc[test_idx, "clock"].to_numpy(),
        "actual": y_test.to_numpy(),
        "forecast": predictions[best_by_cv],
        "ridge": predictions["Ridge"],
        "baseline": predictions["28-day baseline"],
    })
    boost["signed"] = boost["forecast"] - boost["actual"]
    boost["abs"] = boost["signed"].abs()
    boost.to_csv(TABLES / "holdout_predictions.csv", index=False)

    ridge_grid_sensitivity(data, folds, train_idx, test_idx)
    residual_table, residual_preds, residual_params = residual_stage(data, folds, train_idx, test_idx)
    top_cut = boost["actual"].quantile(0.9)
    top = boost["actual"] >= top_cut
    daily_peak = boost.loc[boost.groupby("date")["actual"].idxmax()]
    xmas = boost[boost["date"].isin(pd.to_datetime(["2025-12-25", "2025-12-26"]))]
    regimes = []
    for label, subset in [("Top 10% actual demand", boost[top]), ("Other demand", boost[~top]),
                          ("Daily peak slots", daily_peak), ("Christmas and Boxing Day", xmas)]:
        regimes.append({
            "subset": label, "half_hours": len(subset), "mae": subset["abs"].mean(),
            "signed_error": subset["signed"].mean(),
            "underpredicted_pct": (subset["signed"] < 0).mean() * 100,
        })
    pd.DataFrame(regimes).to_csv(TABLES / "error_regimes.csv", index=False)

    decile = {
        "ridge_top_decile_mae": boost.loc[top, "ridge"].sub(boost.loc[top, "actual"]).abs().mean(),
        "baseline_top_decile_mae": boost.loc[top, "baseline"].sub(boost.loc[top, "actual"]).abs().mean(),
    }
    worst = boost.loc[boost["abs"].idxmax()]
    under = boost.loc[boost["signed"].idxmin()]
    day = boost[boost["date"] == under["date"]][["clock", "actual", "forecast"]]
    day.to_csv(TABLES / "worst_underprediction_day.csv", index=False)

    plots.demand_histogram(pd.read_csv(TABLES / "demand_histogram.csv"))
    plots.daily_profile(pd.read_csv(TABLES / "profile_weekday_weekend.csv", index_col=0))
    plots.cv_by_month(cv_table)
    plots.holdout_bars(holdout)
    plots.day_profile(day, f"{under['date']:%d %B %Y}: largest underprediction", "05_worst_underprediction_day.png")
    plots.predicted_vs_actual(boost)
    plots.peak_error_bars(pd.DataFrame(regimes))

    neso = pd.read_csv(NESO_FORECAST_CSV)
    neso["Date"] = pd.to_datetime(neso["Date"])
    neso = neso[(neso["Date"] >= "2025-10-01") & (neso["Date"] <= "2025-12-31")]
    neso = neso.merge(raw[["SETTLEMENT_DATE", "SETTLEMENT_PERIOD", "ND"]],
                      left_on=["Date", "Settlement_Period"],
                      right_on=["SETTLEMENT_DATE", "SETTLEMENT_PERIOD"])
    neso_error = neso["Demand_Forecast"] - neso["ND"]

    validation_mean = pd.concat([data.loc[v, TARGET] for _, v in folds]).mean()
    headline = {
        "best_by_validation": best_by_cv,
        "best_params": {k: {p: (v if not hasattr(v, "item") else v.item()) for p, v in params.items()}
                        for k, params in best.items()},
        "n_modelled_half_hours": int(len(data)),
        "n_test_half_hours": int(len(test_idx)),
        "validation_mean_gw": validation_mean / 1000,
        "test_mean_gw": y_test.mean() / 1000,
        "worst_abs_date": f"{worst['date']:%d %B %Y}",
        "worst_abs_clock": worst["clock"],
        "worst_abs_signed_gw": worst["signed"] / 1000,
        "under_date": f"{under['date']:%d %B %Y}",
        "under_clock": under["clock"],
        "under_forecast_gw": under["forecast"] / 1000,
        "under_actual_gw": under["actual"] / 1000,
        "under_gap_gw": (under["actual"] - under["forecast"]) / 1000,
        "rfe_gain_pct_boosting": rfe_gain,
        "boosting_mae_all_features": all_features,
        "top_decile_threshold_gw": top_cut / 1000,
        "train_p90_gw": y_train.quantile(0.9) / 1000,
        "test_share_above_train_p90_pct": (y_test > y_train.quantile(0.9)).mean() * 100,
        "bootstrap_ci_boosting_minus_baseline_mw": list(block_bootstrap(boost)),
        "boosting_minus_baseline_mw": float((boost["forecast"] - boost["actual"]).abs().mean()
                                           - (boost["baseline"] - boost["actual"]).abs().mean()),
        "residual_params": {k: {p: (v if not hasattr(v, "item") else v.item()) for p, v in params.items()}
                            for k, params in residual_params.items()},
        "ridge_top_decile_underpredicted_pct": (boost.loc[top, "ridge"] < boost.loc[top, "actual"]).mean() * 100,
        "neso_mae_mw": neso_error.abs().mean(),
        "neso_rmse_mw": float(np.sqrt((neso_error ** 2).mean())),
        "neso_matched_half_hours": int(len(neso)),
        **decile,
        "eda": eda,
    }
    (TABLES / "headline.json").write_text(json.dumps(headline, indent=2, default=float))
    print(cv_table.round(0).to_string())
    print(holdout.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
