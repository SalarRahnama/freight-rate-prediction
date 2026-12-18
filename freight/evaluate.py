"""Two-month expanding windows. Holdout is evaluated only after selection."""
import numpy as np
import pandas as pd

from .data import BASIC, TARGET, check_rates, familiarity
from .model import RateModel, bands, baseline

OPTIONS = {
    "direct": {"direct": True},
    "rpm": {},
    "market": {"signal": "market_index"},
    "direct_market": {"direct": True, "signal": "market_index"},
    "quote": {"signal": "quote_signal"},
}
WINDOWS = ["2025-03-01", "2025-05-01", "2025-07-01"]
LAST = "2025-09-01"
# Locked from pooled March-August dollar MAE, before holdout evaluation.
MAIN, CHART = "market", "rpm"
LOCKED = ["baseline", MAIN, CHART]
EXCLUDED = {"Albany", "Dallas", "Fresno", "Tampa"}


def split(df, start):
    boundary = pd.Timestamp(start)
    a = df[df.date < boundary]
    b = df[(df.date >= boundary) & (df.date < boundary + pd.DateOffset(months=2))]
    assert a.date.max() < b.date.min()
    return a, b


def metrics(y, pred):
    check_rates(pred)
    error = np.asarray(pred) - np.asarray(y)
    return dict(n=len(error), mae=np.abs(error).mean(), rmse=np.sqrt(np.mean(error**2)),
                wape=np.abs(error).sum() / np.abs(y).sum(), bias=error.mean())


def forecast(name, train, test):
    if name == "baseline":
        return baseline(train, test).to_numpy()
    if name == "rpm":
        test = test[BASIC]  # Match the reduced chart schema exactly.
    return RateModel(train, **OPTIONS[name]).predict(test)


def evaluate_window(train, test, names, stage):
    rows = []
    results = pd.DataFrame(dict(actual=test[TARGET], month=test.date.dt.strftime("%b"),
                                equipment=test.equipment, miles=bands(test),
                                lane=familiarity(train, test)))
    for name in names:
        pred = forecast(name, train, test)
        results[name] = pred
        rows.append(dict(stage=stage, model=name, train_n=len(train),
                         train_from=train.date.min().date(), train_to=train.date.max().date(),
                         test_from=test.date.min().date(), test_to=test.date.max().date(),
                         **metrics(test[TARGET], pred)))
    return rows, results


def selection(df):
    rows, frames = [], []
    names = ["baseline", *OPTIONS]
    for date in WINDOWS:
        part, scores = evaluate_window(*split(df, date), names, "selection")
        rows.extend(part)
        frames.append(scores)
    pooled = pd.concat(frames, verify_integrity=True)
    for name in names:
        rows.append(dict(stage="pooled", model=name, **metrics(pooled.actual, pooled[name])))
    return pd.DataFrame(rows), pooled


def slices(stage, frame):
    for column in ["month", "equipment", "miles", "lane"]:
        for key, part in frame.groupby(column):
            for name in LOCKED:
                yield dict(stage=stage, model=name, dimension=column, group=key,
                           **metrics(part.actual, part[name]))


def stress_split(df):
    train, test = split(df, WINDOWS[-1])

    def touches(frame):
        return frame.pickup.isin(EXCLUDED) | frame.delivery.isin(EXCLUDED)

    return train[~touches(train)], test[touches(test)]


def evaluate(df, out):
    development = df[df.date < LAST]
    comparison, pooled = selection(development)
    stress, _ = evaluate_window(*stress_split(development), ["baseline", MAIN], "stress")
    final, holdout = evaluate_window(*split(df, LAST), LOCKED, "holdout")
    scores = pd.concat([comparison, pd.DataFrame(final + stress)], ignore_index=True)
    scores.to_csv(out / "metrics.csv", index=False)
    groups = [*slices("pooled", pooled), *slices("holdout", holdout)]
    pd.DataFrame(groups).to_csv(out / "slices.csv", index=False)
    return scores
