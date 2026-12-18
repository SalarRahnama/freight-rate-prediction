"""Input contracts and diagnostics. No transformations are fitted here."""
from pathlib import Path

import numpy as np
import pandas as pd

CITIES = ["pickup", "delivery"]
COORDS = [f"{c}_{axis}" for c in CITIES for axis in ("lat", "lon")]
BASIC = [*CITIES, "distance", "equipment", "weight", "date"]
FULL = ["load_id", *CITIES, *COORDS, *BASIC[2:], "market_index", "quote_signal"]
PRED = "predicted_rate"
TARGET = "posted_rate"


def resolve(root: Path, name: str) -> Path:
    matches = [d / n for d in (root, root / "data")
               for n in sorted({name, name.replace("_", "-")}) if (d / n).is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected one {name}, found {matches}")
    return matches[0]


def check_ids(frame):
    if frame.load_id.isna().any() or not frame.load_id.is_unique:
        raise ValueError("Missing or duplicate IDs")


def align(template, forecasts):
    for frame in (template, forecasts):
        check_ids(frame)
    if set(template.load_id) != set(forecasts.load_id):
        raise ValueError("Different ID sets")
    result = template[["load_id"]].merge(forecasts, on="load_id", validate="1:1", sort=False)
    check_rates(result[PRED])
    return result


def check_rates(values):
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Expected finite positive rates")


def read_inputs(root):
    train = pd.read_csv(resolve(root, "train_test.csv"))
    future = pd.read_csv(resolve(root, "validation.csv"))
    template = pd.read_csv(resolve(root, "validation_predictions_template.csv"))
    chart = pd.read_csv(resolve(root, "december_chart_inputs.csv"), dtype=str)
    for frame, cols in [(train, FULL + [TARGET]), (future, FULL),
                        (template, ["load_id", PRED]), (chart, BASIC + [PRED])]:
        if list(frame) != cols:
            raise ValueError(f"Unexpected columns: {list(frame)}")
    for frame in (train, future, template):
        check_ids(frame)
    expected = {f"TE-{i:06d}" for i in range(1, 12001)}
    if set(template.load_id) != expected or set(future.load_id) != expected:
        raise ValueError("Unexpected validation IDs")
    if set(train.load_id) & expected:
        raise ValueError("Development and validation overlap")
    for frame in (train, future):
        frame["date"] = pd.to_datetime(frame.date, format="%Y-%m-%d", errors="raise")
        if frame.drop(columns=["market_index", "weight"]).isna().any().any():
            raise ValueError("Unexpected missing fields")
        for c in [*COORDS, "distance", "weight", "market_index", "quote_signal"]:
            if not np.isfinite(frame[c].dropna()).all():
                raise ValueError(f"Invalid {c}")
        check_rates(frame.distance)
        for c in COORDS:
            if frame[c].abs().gt(90 if c.endswith("lat") else 180).any():
                raise ValueError(f"Invalid {c}")
    check_rates(train[TARGET])
    return train, future, template, chart


def cities(frame):
    return set(frame.pickup) | set(frame.delivery)


def familiarity(train, test):
    known = cities(train)
    endpoint = ~test.pickup.isin(known) | ~test.delivery.isin(known)
    seen = pd.MultiIndex.from_frame(test[CITIES]).isin(pd.MultiIndex.from_frame(train[CITIES]))
    return np.select([endpoint, ~seen], ["new city", "new lane"], default="seen lane")


def locations(frame):
    return pd.concat([frame[[c, c + "_lat", c + "_lon"]].set_axis(
        ["city", "lat", "lon"], axis=1) for c in CITIES]).drop_duplicates()


def distance_audit(df):
    a, b, c, d = np.radians(df[COORDS].to_numpy().T)
    h = np.sin((c - a) / 2)**2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2)**2
    arc = 2 * 3958.8 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    return dict(below_arc=int((df.distance < arc).sum()),
                over_double=int((df.distance > 2 * arc).sum()),
                at_floor=int(df.distance.eq(70).sum()),
                double_at_floor=int(((df.distance > 2 * arc) & df.distance.eq(70)).sum()))


def diagnostics(train, future, out):
    summary, monthly = {}, []
    for key, df in [("development", train), ("future", future)]:
        summary[key] = dict(rows=len(df), ids=df.load_id.nunique(), days=df.date.nunique(),
                            start=str(df.date.min().date()), end=str(df.date.max().date()),
                            cities=len(cities(df)), coordinate_pairs=len(locations(df)),
                            duplicates=int(df[FULL[1:]].duplicated().sum()),
                            same_city=int(df.pickup.eq(df.delivery).sum()),
                            missing_weight=int(df.weight.isna().sum()),
                            negative=int(df.weight.lt(0).sum()), zero=int(df.weight.eq(0).sum()),
                            missing_market=int(df.market_index.isna().sum()),
                            **distance_audit(df),
                            types=df.dtypes.astype(str).to_dict())
        numeric = df.select_dtypes("number").copy()
        if TARGET in df:
            numeric["rpm"] = df[TARGET] / df.distance
            summary[key].update(low=int(numeric.rpm.lt(1).sum()),
                                high=int(numeric.rpm.gt(8).sum()),
                                high_long=int((numeric.rpm.gt(8) & df.distance.gt(1000)).sum()))
        numeric.describe(percentiles=[.01, .5, .99]).T.to_csv(out / f"{key}_ranges.csv")
        for month, rows in df.groupby(df.date.dt.strftime("%Y-%m")):
            signals = rows[["quote_signal", "market_index", "distance"]].copy()
            if TARGET in df:
                signals["rpm"] = rows[TARGET] / rows.distance
            rho = signals.corr(method="spearman")
            record = dict(month=month, n=len(rows))
            if TARGET in df:
                record["rpm_median"] = signals.rpm.median()
            for col in ("quote_signal", "market_index"):
                record[col + "_median"] = signals[col].median()
                for target in ("distance", "rpm"):
                    record[col + "_" + target] = rho.at[col, target] if target in rho else np.nan
            monthly.append(record)
    pd.DataFrame(monthly).to_csv(out / "signals.csv", index=False)
    group = familiarity(train, future)
    summary.update(new_cities=sorted(cities(future) - cities(train)),
                   new_endpoint=int((group == "new city").sum()),
                   unseen_lane=int((group != "seen lane").sum()),
                   joint_locations=len(locations(pd.concat([train, future]))))
    return summary
