"""Run from the checkout with raw files and results stored externally."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "2"
os.environ["MPLBACKEND"] = "Agg"

import pandas as pd
from PIL import Image

from .data import BASIC, PRED, align, check_rates, diagnostics, read_inputs, resolve
from .evaluate import CHART, MAIN, evaluate, forecast
from .report import render


def write_outputs(train, future, template, chart, out):
    predictions = future[["load_id"]].copy()
    predictions[PRED] = forecast(MAIN, train, future)
    result = align(template, predictions)
    path = out / "validation_predictions.csv"
    result.to_csv(path, index=False, float_format="%.2f")
    saved = pd.read_csv(path)
    if list(saved) != ["load_id", PRED] or not saved.load_id.equals(template.load_id):
        raise ValueError("Serialized template mismatch")
    check_rates(saved[PRED])

    completed = chart.copy()
    completed[PRED] = forecast(CHART, train, chart[BASIC])
    path = out / "data" / "december_chart_inputs.csv"
    path.parent.mkdir(exist_ok=True)
    completed.to_csv(path, index=False, float_format="%.2f")
    saved = pd.read_csv(path, dtype=str)
    pd.testing.assert_frame_equal(saved[BASIC], chart[BASIC])
    check_rates(pd.to_numeric(saved[PRED]))


def score(script, out):
    chart = out / "scorer_results" / "candidate_december.png"
    chart.unlink(missing_ok=True)
    command = [sys.executable, str(script), "--predictions", "validation_predictions.csv",
               "--december-predictions", "data/december_chart_inputs.csv",
               "--output-dir", "scorer_results"]
    process = subprocess.run(command, cwd=out, capture_output=True, text=True)
    (out / "scorer.log").write_text(process.stdout + process.stderr, encoding="utf-8")
    print(process.stdout, process.stderr)
    process.check_returncode()
    with Image.open(chart, formats=["PNG"]) as image:
        image.load()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.input_dir.resolve(), args.output_dir.resolve()
    chart_input = resolve(root, "december_chart_inputs.csv")
    if out == root or (out / "data" / "december_chart_inputs.csv").resolve() == chart_input.resolve():
        parser.error("Choose a separate output directory")
    script = resolve(root, "score.py")
    train, future, template, chart = read_inputs(root)
    out.mkdir(parents=True, exist_ok=True)
    audit = diagnostics(train, future, out)
    (out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    scores = evaluate(train, out)
    print(scores.round(4).to_string(index=False), flush=True)
    write_outputs(train, future, template, chart, out)
    score(script, out)
    render(out)


if __name__ == "__main__":
    main()
