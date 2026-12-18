from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from freight import run
from freight.data import BASIC, PRED, align, check_rates, familiarity, resolve
from freight.evaluate import EXCLUDED, LAST, OPTIONS, WINDOWS, metrics, qualifies, split, stress_split
from freight.model import Features, RateModel, baseline, lgb, recency_weights


@pytest.fixture
def loads():
    return pd.DataFrame({
        "date": pd.date_range("2025-01-01", "2025-10-31"),
        "load_id": [f"case-{i}" for i in range(304)],
        "pickup": ["A", "B"] * 152, "delivery": ["B", "A"] * 152,
        "pickup_lat": [30., 31.] * 152, "pickup_lon": -75.,
        "delivery_lat": [31., 30.] * 152, "delivery_lon": -75.,
        "distance": np.arange(304) + 100., "posted_rate": np.arange(304) + 300.,
        "weight": 10000., "equipment": "Van", "market_index": 1., "quote_signal": 0.,
    })


@pytest.mark.parametrize("start", WINDOWS + [LAST])
def test_whole_dates(loads, start):
    boundary = pd.Timestamp(start)
    repeated = pd.concat([loads, loads]).sample(frac=1, random_state=5)
    train, test = split(repeated, start)
    assert train.date.max() == boundary - pd.Timedelta(days=1)
    assert test.date.min() == boundary
    assert test.date.max() == boundary + pd.DateOffset(months=2) - pd.Timedelta(days=1)
    assert len(test) == 2 * test.date.nunique()
    if start != LAST:
        assert test.date.max() < pd.Timestamp(LAST)


def test_features_are_local(loads):
    train, test = split(loads, LAST)
    test = test.copy()
    test.loc[test.index[0], ["pickup", "pickup_lat"]] = ["New", 39.]
    test.loc[test.index[1], "pickup_lat"] = 20.
    test.loc[test.index[:3], "weight"] = [-200., np.nan, 0.]
    test.loc[test.index[0], "market_index"] = np.nan
    feat = Features(train, "market_index")
    full = feat.transform(test)
    assert "New" not in feat.coords.index
    assert pd.isna(full.pickup.iloc[0]) and full.pickup_lat.iloc[0] == 39.
    assert full.weight.iloc[:3].isna().all()
    assert full.invalid_weight.iloc[:3].tolist() == [1, 0, 1]
    assert pd.isna(full.market_index.iloc[0])
    assert not {"date", "posted_rate", "load_id", "quote_signal"}.intersection(full)
    reduced = Features(train).transform(test[BASIC])
    assert pd.isna(reduced.pickup_lat.iloc[0])
    assert reduced.pickup_lat.iloc[1] == feat.coords.loc[test.pickup.iloc[1], "lat"]
    assert reduced.pickup_lat.iloc[1] != 20.
    check_rates(RateModel(train, signal="market_index").predict(test))


def test_reduced_schema(loads):
    train, test = split(loads, LAST)
    model = RateModel(train)
    chart = test[BASIC].astype(str)
    prediction = model.predict(chart)
    check_rates(prediction)
    np.testing.assert_array_equal(prediction, model.predict(test))
    np.testing.assert_array_equal(prediction[::-1], model.predict(test.iloc[::-1]))


def test_stress_excludes_either_endpoint(loads):
    loads.loc[::4, "pickup"] = "Dallas"
    loads.loc[1::4, "delivery"] = "Tampa"
    a, b = stress_split(loads)
    assert len(a) and len(b)
    assert not (set(a.pickup) | set(a.delivery)) & EXCLUDED
    assert (familiarity(a, b) == "new city").all()


def test_direction_and_fallbacks(loads):
    train = loads.iloc[:3].copy()
    train["equipment"] = ["Van", "Van", "Box"]
    train["distance"] = 100.
    train["posted_rate"] = [100., 300., 500.]
    test = train.copy()
    test["distance"] = [100., 600., 100.]
    test["equipment"] = ["Van", "Van", "Other"]
    np.testing.assert_allclose(baseline(train, test), [200., 1200., 300.])
    assert list(familiarity(train.iloc[:1], test)) == ["seen lane", "new lane", "seen lane"]


def test_align_preserves_template():
    template = pd.DataFrame({"load_id": ["B", "A"], PRED: np.nan})
    frame = pd.DataFrame({"load_id": ["A", "B"], PRED: [2., 3.]})
    output = align(template, frame)
    assert list(output) == ["load_id", PRED]
    assert output[PRED].tolist() == [3., 2.]


@pytest.mark.parametrize("ids", [["A", "A"], ["A", None], ["A"], ["A", "C"]])
def test_bad_keys(ids):
    good = pd.DataFrame({"load_id": ["A", "B"], PRED: 7.})
    bad = pd.DataFrame({"load_id": ids, PRED: 1.})
    for left, right in [(good, bad), (bad, good)]:
        with pytest.raises(ValueError):
            align(left, right)


@pytest.mark.parametrize("value", [np.nan, -1., 0., np.inf, -np.inf])
def test_invalid_predictions(value):
    with pytest.raises(ValueError):
        check_rates(np.array([1., value]))


def test_metric_units():
    stats = metrics(np.array([10., 30.]), np.array([14., 24.]))
    assert stats == dict(n=2, mae=5., rmse=np.sqrt(26), bias=-1., wape=.25)


def test_ambiguous_path(tmp_path: Path):
    (tmp_path / "data").mkdir()
    file = tmp_path / "data" / "train_test.csv"
    file.touch()
    assert resolve(tmp_path, "train_test.csv") == file
    (tmp_path / "train-test.csv").touch()
    with pytest.raises(ValueError):
        resolve(tmp_path, "train_test.csv")


def test_calendar_weights_are_row_aligned(loads):
    examples = loads.iloc[[0, 30, 60]].sample(frac=1, random_state=8)
    weights = recency_weights(examples)
    assert weights.index.equals(examples.index)
    assert weights.to_dict() == {0: .25, 30: .5, 60: 1.}


@pytest.mark.parametrize("name", list(OPTIONS))
def test_training_weights_after_city_exclusion(loads, monkeypatch, name):
    # The last June day disappears. July and August must not move the cutoff.
    loads.loc[loads.date == "2025-06-30", "delivery"] = "Dallas"
    train, _ = stress_split(loads)
    train = train.sample(frac=1, random_state=11)
    monkeypatch.setattr(lgb, "train", lambda params, dataset, **kwargs: dataset)
    dataset = RateModel(train, **OPTIONS[name]).booster
    if name == "market_recent":
        age = (pd.Timestamp("2025-06-29") - train.date).dt.days
        np.testing.assert_array_equal(dataset.weight, 2.0 ** (-age / 30.0))
    else:
        assert dataset.weight is None


def test_recency_is_only_a_fit_weight(loads):
    train, test = split(loads, LAST)
    original = Features(train, "market_index").transform(test)
    model = RateModel(train, **OPTIONS["market_recent"])
    changed = test.assign(posted_rate=-1., date=test.date + pd.Timedelta(days=7),
                          load_id="unused", quote_signal=999.)
    pd.testing.assert_frame_equal(original, model.features.transform(changed))
    np.testing.assert_array_equal(model.predict(test), model.predict(changed))
    assert not {"date", "age_days", "posted_rate", "load_id"}.intersection(original)


def test_final_paths(loads, tmp_path, monkeypatch):
    train, future = split(loads, LAST)
    future = future.drop(columns="posted_rate")
    template = future[["load_id"]].iloc[::-1].reset_index(drop=True)
    chart = future[BASIC].head(7).reset_index(drop=True).astype(str)
    calls = []

    def capture(name, history, inputs):
        assert history is train
        calls.append((name, list(inputs)))
        return np.ones(len(inputs))

    monkeypatch.setattr(run, "forecast", capture)
    run.write_outputs(train, future, template, chart, tmp_path)
    assert calls == [("market_recent", list(future)), ("rpm", BASIC)]
    assert OPTIONS["rpm"] == {}


def test_pooling_and_scores_ignore_recency(loads, monkeypatch):
    from freight import evaluate

    # One early error should contribute exactly once across all three windows.
    def forecast(name, train, test):
        pred = test.posted_rate.to_numpy().copy()
        if test.date.min().month == 3:
            pred[0] += 12.
        return pred

    monkeypatch.setattr(evaluate, "forecast", forecast)
    scores, pooled = evaluate.selection(loads)
    expected = loads.loc[loads.date.between("2025-03-01", "2025-08-31")]
    assert pooled.index.equals(expected.index)
    row = scores.query("stage == 'pooled' and model == 'market_recent'").iloc[0]
    assert row.mae == row.bias == 12 / len(expected)
    assert row.rmse == pytest.approx(12 / np.sqrt(len(expected)))
    assert row.wape == pytest.approx(12 / expected.posted_rate.sum())


def test_revision_requires_every_fold_and_best_pool():
    rows = [("selection", date, name, mae) for date in WINDOWS
            for name, mae in [("market", 2.), ("market_recent", 1.)]]
    rows += [("pooled", None, name, mae)
             for name, mae in [("market", 2.), ("market_recent", 1.), ("rpm", 3.)]]
    rows.append(("diagnostic", None, "market_recent", 100.))
    scores = pd.DataFrame(rows, columns=["stage", "test_from", "model", "mae"])
    assert qualifies(scores)
    scores.loc[0, "mae"] = .9
    assert not qualifies(scores)
    scores.loc[0, "mae"] = 2.
    scores.loc[scores.model == "rpm", "mae"] = .75
    assert not qualifies(scores)
