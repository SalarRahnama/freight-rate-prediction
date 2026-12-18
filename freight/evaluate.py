"""Two-month expanding windows with separate retrospective diagnostics."""
import numpy as np
import pandas as pd

from .data import BASIC, TARGET, check_rates, familiarity
from .model import RateModel, bands, baseline

OPTIONS = {
    "direct": {"direct": True},
    "rpm": {},
    "market": {"signal": "market_index"},
    "market_recent": {"signal": "market_index", "recent": True},
    "direct_market": {"direct": True, "signal": "market_index"},
    "quote": {"signal": "quote_signal"},
}
WINDOWS = ["2025-03-01", "2025-05-01", "2025-07-01"]
LAST = "2025-09-01"
SHIFTED = ["2025-04-01", "2025-06-01", "2025-08-01"]
ORIGINAL, MAIN, CHART = "market", "market_recent", "rpm"
COMPARATORS = ["baseline", ORIGINAL, MAIN, CHART]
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
            for name in COMPARATORS:
                yield dict(stage=stage, model=name, dimension=column, group=key,
                           **metrics(part.actual, part[name]))


def stress_split(df):
    train, test = split(df, WINDOWS[-1])

    def touches(frame):
        return frame.pickup.isin(EXCLUDED) | frame.delivery.isin(EXCLUDED)

    return train[~touches(train)], test[touches(test)]


def qualifies(comparison):
    """Only original nonoverlapping windows enter the revision decision."""
    folds = comparison.query("stage == 'selection'").pivot(
        index="test_from", columns="model", values="mae")
    pooled = comparison.query("stage == 'pooled'").set_index("model").mae
    return (len(folds) == len(WINDOWS)
            and (folds[MAIN] < folds[ORIGINAL]).all()
            and pooled[MAIN] < pooled.drop(MAIN).min())


def evaluate(df, out):
    development = df[df.date < LAST]
    comparison, pooled = selection(development)
    if not qualifies(comparison):
        raise ValueError("Revision did not qualify on original folds. Stopping before inference.")
    stress, _ = evaluate_window(*stress_split(development), ["baseline", ORIGINAL, MAIN], "stress")
    final, diagnostic = evaluate_window(*split(df, LAST), COMPARATORS, "diagnostic")
    scores = pd.concat([comparison, pd.DataFrame(final + stress)], ignore_index=True)
    scores.to_csv(out / "metrics.csv", index=False)
    groups = [*slices("pooled", pooled), *slices("diagnostic", diagnostic)]
    pd.DataFrame(groups).to_csv(out / "slices.csv", index=False)
    sensitivity = []
    for start in SHIFTED:
        rows, _ = evaluate_window(*split(df, start), [ORIGINAL, MAIN], "sensitivity")
        sensitivity.extend(rows)
    pd.DataFrame(sensitivity).to_csv(out / "sensitivity.csv", index=False)
    return scores
