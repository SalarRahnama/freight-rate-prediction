"""Training-only lookups and robust CPU regressors."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from .data import BASIC, CITIES, TARGET, locations

BANDS = ["<250", "250-499", "500-999", "1000-1499", "1500+"]
CATEGORICAL = [*CITIES, "equipment", "weekday"]
PARAMS = dict(objective="regression_l1", learning_rate=.055, num_leaves=31,
              min_data_in_leaf=35, lambda_l2=1., seed=42, deterministic=True,
              force_col_wise=True, num_threads=2, verbosity=-1)
ROUNDS = 240


def bands(df):
    return pd.cut(df.distance, [0, 250, 500, 1000, 1500, np.inf],
                  labels=BANDS, right=False).astype(str)


def baseline(train, test):
    rpm = train[TARGET] / train.distance
    by_group = rpm.groupby([train.equipment, bands(train)]).median()
    by_eq = rpm.groupby(train.equipment).median()
    keys = pd.MultiIndex.from_arrays([test.equipment, bands(test)])
    medians = pd.Series(by_group.reindex(keys).to_numpy(), index=test.index)
    return medians.fillna(test.equipment.map(by_eq)).fillna(rpm.median()) * test.distance


class Features:
    """Recover omitted locations for the chart, never replace supplied coordinates."""

    def __init__(self, train, signal=None):
        self.coords = locations(train).groupby("city")[["lat", "lon"]].median()
        self.levels = {c: sorted(train[c].unique()) for c in CITIES + ["equipment"]}
        self.signal = signal

    def transform(self, df):
        x = df[BASIC].copy()
        x["weekday"] = pd.to_datetime(x.pop("date")).dt.dayofweek.astype("category")
        x["distance"] = pd.to_numeric(x.distance)
        weight = pd.to_numeric(x.weight)
        x["invalid_weight"] = weight.le(0).astype(int)
        x["weight"] = weight.where(weight > 0)
        for c in CITIES:
            for axis in ("lat", "lon"):
                name = c + "_" + axis
                x[name] = df[name] if name in df else df[c].map(self.coords[axis])
        for axis in ("lat", "lon"):
            x["delta_" + axis] = x["delivery_" + axis] - x["pickup_" + axis]
        for c, levels in self.levels.items():
            x[c] = pd.Categorical(x[c], categories=levels)
        if self.signal:
            x[self.signal] = df[self.signal]
        return x


def recency_weights(train):
    """Discount older loads from this fit's last observed day, including after exclusions."""
    age_days = (train["date"].max() - train["date"]).dt.days
    return 2.0 ** (-age_days / 30.0)


class RateModel:
    def __init__(self, train, *, direct=False, signal=None, recent=False):
        self.features = Features(train, signal)
        self.direct = direct
        y = train[TARGET] if direct else train[TARGET] / train.distance
        weights = recency_weights(train) if recent else None
        dataset = lgb.Dataset(self.features.transform(train), label=y, weight=weights,
                              categorical_feature=CATEGORICAL)
        self.booster = lgb.train(PARAMS, dataset, num_boost_round=ROUNDS)

    def predict(self, df):
        result = self.booster.predict(self.features.transform(df), num_threads=2)
        return result if self.direct else result * pd.to_numeric(df.distance).to_numpy()
