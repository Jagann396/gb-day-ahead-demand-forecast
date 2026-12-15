# Day-ahead power demand in Great Britain

Repository: https://github.com/Jagann396/gb-day-ahead-demand-forecast

LDS7003M Component 2 group project. Forecasts NESO National Demand (MW) for every half-hour of the next UK settlement day at 12:00 the day before, using calendar features and demand lagged 28, 35 and 42 days.

## Data

- NESO Historic Demand Data 2025, 17,520 half-hourly rows and 22 fields, resource last updated 9 June 2026
  https://www.neso.energy/data-portal/historic-demand-data
- NESO Day Ahead Half Hourly Demand Forecast Performance, used only to compare against NESO's published forecast on the test dates
  https://www.neso.energy/data-portal/day-ahead-half-hourly-demand-forecast-performance
- Both files are in `data/`. Open Government style licence: https://www.neso.energy/data-portal/neso-open-licence

## Run

```powershell
pip install -r requirements.txt
python run_analysis.py
```

Tested with Python 3.14.7 and the package versions pinned in `requirements.txt`. Takes about 2 minutes. Everything is seeded (7003). It writes tables to `outputs/tables` and charts to `outputs/figures`.

## Method

1. Audit the file, build UTC timestamps from settlement date and period, and handle the 46 and 50 period clock-change days.
2. Features known at noon the day before: 10 calendar inputs (two time-of-day harmonics, weekly and annual cycle, weekend, England and Wales bank holiday) and 6 lag inputs (same local half-hour and daily mean demand 28, 35 and 42 days earlier). The first eligible target date is 12 February.
3. Standardise and rank features with RFE (Ridge) inside every fold, keeping 10, 14 or all 16.
4. Models: a 28-day baseline, Ridge, random forest (64 trees) and histogram gradient boosting.
5. Validation: five expanding-window folds with monthly validation blocks (April to August) and a 28-day gap, because ordinary shuffled k-fold would leak future days. GridSearchCV tests 33 combinations on mean validation MAE.
6. Final holdout: 1 October to 31 December, scored once with the settings fixed.

## Results

| Method | CV MAE | Test MAE | Test RMSE | Test R2 |
|---|---|---|---|---|
| 28-day baseline | 2,117 | 3,083 | 3,906 | 0.542 |
| Ridge | 3,907 | 2,804 | 3,608 | 0.609 |
| Random forest | 2,098 | 4,466 | 5,504 | 0.091 |
| Histogram boosting | 2,016 | 3,414 | 4,411 | 0.416 |

Boosting has the lowest validation MAE but Ridge wins the holdout, reducing MAE by 9.1% against the baseline. All models underpredict the highest-demand half-hours (the top decile starts at 36.7 GW). NESO's published forecast scores 652 MW MAE on the same half-hours.

## Known limitations

- Ridge's best alpha (100) is the top of its grid, and its validation MAE is worse than the baseline's (mean fold R2 is negative, see `cv_metrics_summary.csv`) even though it wins the holdout. `ridge_grid_sensitivity.csv` shows what happens with alpha up to 10,000: validation MAE improves (2,396 MW) but the test MAE rises to 4,235 MW, worse than the baseline. Ridge's holdout win therefore depends on the grid, and should be presented as such.
- England and Wales bank holidays are listed in `src/config.py` for 2025 only; the code raises a clear error for other years until they are added.
- Validation months (April to August) are milder than the October to December holdout, so validation ranks models differently from the holdout.
- The modelled sample is 15,504 half-hours (12 February to 31 December), of which 4,418 are the test.

## Accuracy experiment (not adopted)

`run_analysis.py` also tests predicting the change from the 28-day lag with six extra features, and a blend of the three models (`outputs/tables/residual_models_results.csv`). The blend improves validation MAE to 1,818 MW but gives 3,244 MW on the holdout, worse than the baseline. We kept the original models: choosing a model by its holdout score would make the holdout no longer an independent test.

## Brief checklist

| Requirement | Where |
|---|---|
| Dataset choice, source, size, date, limits | slides 2, 3, 14 |
| EDA, outliers, correlations | slides 4, 5, `eda_summary.json` |
| Missing data, cleaning, clock changes | slide 6, `data_audit.csv` |
| Feature engineering, scaling | slide 7, `src/features.py` |
| At least three algorithms | slide 8, `src/models.py` |
| Cross-validation | slide 9, `src/validation.py` |
| RMSE, MAE, R2 | slide 11, `holdout_results.csv`, `cv_metrics_summary.csv` |
| RFE | slides 7, 10, 17, `rfe_selected_features.csv` |
| GridSearchCV | slide 10, `grid_search_results.csv` |
| Applications and ethics | slides 13, 14 |
| Critique and limits | slides 12, 15, 18 |
| Individual reflections | last slide of each submission file (slides 19 to 22 in the group deck) |
| Repository link | slide 16, https://github.com/Jagann396/gb-day-ahead-demand-forecast |
