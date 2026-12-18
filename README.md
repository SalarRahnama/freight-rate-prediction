# Freight rate prediction

Predict the total posted price of a truckload in US dollars. One command runs the audit,
chronological comparisons, final fits, ID alignment, original scorer and four-page report.
The scorer checks file contracts and draws the chart. Hidden accuracy is unknown.

## Reproduce

Tested with 64-bit CPython 3.11.9 on Windows. From the checkout, use PowerShell.
Keep the original materials outside this repository. Supply each file once in the
input directory or its `data` subdirectory. Hyphen and underscore variants work.
The original assessment and its requirements file need no copying into the project.

| Input | Also accepted |
| --- | --- |
| `train-test.csv` | `train_test.csv` |
| `validation.csv` | |
| `validation-predictions-template.csv` | `validation_predictions_template.csv` |
| `december-chart-inputs.csv` | `december_chart_inputs.csv` |
| `score.py` | Use the original trusted script unchanged |

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m freight.run --input-dir "E:\Spotter" --output-dir "E:\Spotter\submission-v2"
```

With the environment active, the last command is equivalent to

```powershell
python -m freight.run --input-dir "E:\Spotter" --output-dir "E:\Spotter\submission-v2"
```

Change both paths as needed. Use a separate output directory. Reruns replace generated
files there. The pinned dependencies include the scorer's NumPy, pandas and Matplotlib
requirements. CPU training uses two threads and seed 42. Plotting uses Agg.

## Decision and local results

I used dollar MAE per load because no ranking metric was supplied. Each training
period starts January 1, 2025 and ends the day before a two-month forecast. Pooling
counts each March-August prediction once. All metrics are unweighted.

| Forecast | Train n | Test n | Baseline | Plain RPM | Index v1 | Index v2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mar-Apr | 9,255 | 9,855 | $163.61 | $151.67 | $114.04 | $112.49 |
| May-Jun | 19,110 | 9,696 | $198.50 | $197.47 | $117.05 | $116.52 |
| Jul-Aug | 28,806 | 9,671 | $143.42 | $105.79 | $105.51 | $105.08 |
| Pooled selection | varies | 29,222 | $168.51 | $151.68 | $112.21 | **$111.37** |
| Sep-Oct diagnostic | 38,477 | 9,523 | $143.55 | **$100.14** | $169.36 | $115.75 |

**Why revise?** V1 selected the unweighted index model on March-August MAE.
The initial audit covered September-October correlations. When the reserved model
scores became available, v1 underpriced by $147.29 on average. The median index
fell from August to September while median dollars per mile (RPM) rose. A subsequent
independent review explored recency weighting, elapsed time and robust additive
models. September-October is a retrospective diagnostic for v2. No fresh labeled
holdout remains.

**One change.** `market_recent` keeps v1's LightGBM absolute loss, 240 rounds,
features and RPM target. Each training load receives weight
`2 ** (-age_days / 30)`, counting calendar days back from the latest date in that
fit, after any city exclusions. This gives newer prices more influence when market
conditions change while retaining all loads. The monthly half-life is a practical
assumption. I did no half-life search, weight normalization or dollar adjustment.

V2 improved on v1 in every original fold and had the lowest pooled MAE. The $0.84
pooled gain is small. The larger $53.61 retrospective improvement still leaves
-$84.23 signed bias, $636.49 RMSE and 4.84% WAPE. Plain RPM led in September-October
but trailed in the original pool. I used the original folds for the decision.
The results do not establish statistical significance or future accuracy.

### Additional checks

The shifted two-month windows overlap the original tests. August-September includes
previously examined September observations. These checks are dependent and excluded
from pooling. The separate stress test removed Albany, Dallas, Fresno and Tampa from
both training endpoints and scored July-August loads touching them.

| MAE per load | Test n | Index v1 | Index v2 |
| --- | ---: | ---: | ---: |
| Apr-May | 9,732 | $100.76 | $99.70 |
| Jun-Jul | 9,695 | $119.61 | $118.08 |
| Aug-Sep | 9,429 | $151.67 | $123.04 |
| Four-city stress | 934 | $145.99 | $144.88 |

Stress baseline MAE was $193.28. Four cities are a limited proxy for the 1,447
final loads touching a new city.

### Models and safeguards

- The baseline multiplies mileage by training median RPM for equipment and
  mileage band, falling back to equipment and then overall median.
- The trees use distance, equipment, weight, weekday, endpoint categories, supplied
  coordinates and signed differences. Both index models add `market_index`, assumed
  available at quote time where present. Direct dollars with the index averaged
  $119.82 pooled MAE. Adding only `quote_signal` to plain RPM averaged $159.05.
  Its monthly correlation with RPM repeatedly reversed, so I excluded it.
- Each fit learns categories, city coordinates and trees from its training rows.
  Negative weights are flagged and treated as missing. Trees handle missing weights,
  missing indices and unknown cities natively. All valid labels remain, including
  extremes. No IDs, positions, elapsed time or target encodings enter the trees.
- The final fit uses all 48,000 labeled loads. Predicted RPM times miles gives total
  dollars. November-December labels are unavailable. The fixed December chart keeps
  the unweighted plain RPM model. It was backtested with the same six input fields,
  getting coordinates solely from training cities. Only weekday varies on that lane,
  so it cannot forecast holiday shocks.

## Inspect the run

- `freight/data.py` checks inputs, profiles shifts and enforces the one-to-one ID join.
- `freight/model.py` defines features and both estimators. `freight/evaluate.py`
  checks the revision criteria before inference. Shifted tests go to
  `sensitivity.csv`. See `metrics.csv` for fold dates,
  counts, MAE, RMSE, WAPE (sum absolute error / sum absolute actual) and bias
  (mean prediction minus actual). `slices.csv` breaks down errors by month,
  equipment, mileage and directional lane familiarity.
- `freight/run.py` writes `validation_predictions.csv` and `data/december_chart_inputs.csv`
  to cents, checks the saved files and invokes the external scorer in the output
  directory. See `scorer.log` and `scorer_results/candidate_december.png`.
- `freight/report.py` creates `freight_rate_report.pdf` from the saved results.
  Audit details are in `audit.json`, `signals.csv` and the two `*_ranges.csv` files.
