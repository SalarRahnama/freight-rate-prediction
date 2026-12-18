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
.\.venv\Scripts\python.exe -m freight.run --input-dir "E:\Spotter" --output-dir "E:\Spotter\submission"
```

With the environment active, the last command is equivalent to

```powershell
python -m freight.run --input-dir "E:\Spotter" --output-dir "E:\Spotter\submission"
```

Change both paths as needed. Use a separate output directory. Reruns replace generated
files there. The pinned dependencies include the scorer's NumPy, pandas and Matplotlib
requirements. CPU training uses two threads and seed 42. Plotting uses Agg.

## Decision and local results

I chose the lowest pooled dollar MAE over three expanding windows. Each fit starts
January 1, 2025 and ends the day before a two-month forecast. This matches the final
horizon and keeps whole dates together. The initial data audit included September and
October distributions and signal correlations. I fixed the model and settings before
scoring that window and kept it separate from selection.

| Test period | Training loads | Test loads | Baseline MAE | Selected MAE | Chart model MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mar-Apr | 9,255 | 9,855 | $163.61 | $114.04 | $151.67 |
| May-Jun | 19,110 | 9,696 | $198.50 | $117.05 | $197.47 |
| Jul-Aug | 28,806 | 9,671 | $143.42 | $105.51 | $105.79 |
| Pooled selection | varies | 29,222 | $168.51 | $112.21 | $151.68 |
| Sep-Oct holdout | 38,477 | 9,523 | $143.55 | $169.36 | $100.14 |

- **Baseline.** Training median dollars per mile (RPM) by equipment and mileage band,
  falling back to equipment and then overall median, multiplied by miles.
- **Selected.** LightGBM with absolute loss predicts RPM, converted back to dollars.
  The trees use distance, equipment, weight, weekday, directional cities, coordinates,
  signed coordinate differences and `market_index`. Direct dollars with the index
  averaged $119.82 MAE. Adding only `quote_signal` to plain RPM averaged $159.05.
  Its monthly rank correlation with RPM repeatedly reversed, so I excluded it.
- **Controls.** Each fold learns categories, coordinate lookups and trees from its
  training rows. Negative weights get a flag and become missing. Trees handle missing
  weights, missing indices and unknown cities natively. All positive labels, including
  extremes, remain. No ID, row position, future label or target encoding enters training.
- **Limits.** The baseline won the holdout. The selected model's bias was -$147.29,
  RMSE $651.58 and WAPE 7.08%. The index fell as median RPM rose into September.
  Its availability at quote time is assumed. The holdout result warrants monitoring
  when market conditions change. A separate four-city exclusion test gave $145.99
  MAE on 934 loads versus $193.28 for the baseline. Unseen endpoints affect 1,447
  final loads. The stress test cannot establish accuracy for those cities.
- **Refit.** Both regressors use all 48,000 labeled loads for final inference.
  December's six input fields omit the index and coordinates. The plain RPM model
  was tested on exactly those fields, recovering locations only from each training
  fold. Weekday is its sole time feature, so it cannot forecast holiday shocks.

## Inspect the run

- `freight/data.py` checks inputs, profiles shifts and enforces the one-to-one ID join.
- `freight/model.py` defines features and both estimators. `freight/evaluate.py`
  reproduces the comparisons with fixed choices. See `metrics.csv` for fold dates,
  counts, MAE, RMSE, WAPE (sum absolute error / sum absolute actual) and bias
  (mean prediction minus actual). `slices.csv` breaks down errors by month,
  equipment, mileage and directional lane familiarity.
- `freight/run.py` writes `validation_predictions.csv` and `data/december_chart_inputs.csv`
  to cents, checks the saved files and invokes the external scorer in the output
  directory. See `scorer.log` and `scorer_results/candidate_december.png`.
- `freight/report.py` creates `freight_rate_report.pdf` from the saved results.
  Audit details are in `audit.json`, `signals.csv` and the two `*_ranges.csv` files.
