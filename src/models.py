from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import RFE
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import SEED

FEATURE_COUNTS = [10, 14, 16]


def make_pipeline(estimator):
    return Pipeline([
        ("scale", StandardScaler()),
        ("select", RFE(Ridge(alpha=1.0), n_features_to_select=16, step=2)),
        ("model", estimator),
    ])


def candidates():
    return {
        "Ridge": (
            make_pipeline(Ridge()),
            {"model__alpha": [0.1, 10.0, 100.0], "select__n_features_to_select": FEATURE_COUNTS},
        ),
        "Random forest": (
            make_pipeline(RandomForestRegressor(n_estimators=64, max_features=0.8, n_jobs=-1, random_state=SEED)),
            {
                "model__max_depth": [10, 18],
                "model__min_samples_leaf": [3, 10],
                "select__n_features_to_select": FEATURE_COUNTS,
            },
        ),
        "Histogram boosting": (
            make_pipeline(HistGradientBoostingRegressor(max_iter=140, early_stopping=False, random_state=SEED)),
            {
                "model__learning_rate": [0.05, 0.10],
                "model__max_leaf_nodes": [15, 31],
                "select__n_features_to_select": FEATURE_COUNTS,
            },
        ),
    }


class ResidualRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, model=None, anchor="lag28_same_slot"):
        self.model = model
        self.anchor = anchor

    def fit(self, X, y):
        self.model_ = clone(self.model).fit(X, y - X[self.anchor].to_numpy())
        return self

    def predict(self, X):
        return self.model_.predict(X) + X[self.anchor].to_numpy()


def residual_candidates():
    counts = [10, 14, 20]
    return {
        "Ridge (residual)": (
            ResidualRegressor(make_pipeline(Ridge())),
            {"model__model__alpha": [0.1, 10.0, 100.0, 1000.0],
             "model__select__n_features_to_select": counts},
        ),
        "Random forest (residual)": (
            ResidualRegressor(make_pipeline(
                RandomForestRegressor(n_estimators=64, max_features=0.8, n_jobs=-1, random_state=SEED))),
            {"model__model__max_depth": [10, 18], "model__model__min_samples_leaf": [3, 10],
             "model__select__n_features_to_select": counts},
        ),
        "Histogram boosting (residual)": (
            ResidualRegressor(make_pipeline(
                HistGradientBoostingRegressor(max_iter=140, early_stopping=False, random_state=SEED))),
            {"model__model__learning_rate": [0.05, 0.10], "model__model__max_leaf_nodes": [15, 31],
             "model__model__min_samples_leaf": [20, 40], "model__select__n_features_to_select": counts},
        ),
    }
