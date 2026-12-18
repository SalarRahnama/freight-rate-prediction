"""Render the four-page local evaluation from aggregate artifacts and the scorer PNG."""
import json

import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

from .evaluate import CHART, MAIN, ORIGINAL
from .model import BANDS, PARAMS, ROUNDS

INK = "#133144"
TEAL = "#006B68"
RUST = "#A53F20"
LIGHT = "#E2F3EF"
GREY = "#4A6373"
W = 524
LEFT = 44
HEIGHT = 792


def dollars(n):
    return f"${n:,.2f}"


class Page:
    """All content positions are measured from the top of a US letter page."""

    def __init__(self, canvas, number, section, title):
        self.c = canvas
        self.box(0, 0, 612, 7, TEAL)
        self.text(LEFT, 36, "FREIGHT RATE PREDICTION     /     2025", 9, TEAL, True)
        self.text(568, 36, section.upper(), 9, GREY, True, right=True)
        self.text(LEFT, 76, title, 25, INK, True)
        self.box(LEFT, 747, W, 1, "#CBDCDF")
        self.text(LEFT, 765, "Salar Rahnama    /    Machine Learning Engineering", 9, GREY)
        self.text(568, 765, f"{number:02d}   /   04", 9, TEAL, True, right=True)
        self.y = 90

    def box(self, x, y, w, h, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x, HEIGHT - y - h, w, h, fill=1, stroke=0)

    def text(self, x, y, label, size, color, bold=False, right=False):
        self.c.setFillColor(HexColor(color))
        self.c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        draw = self.c.drawRightString if right else self.c.drawString
        draw(x, HEIGHT - y, label)

    def paragraph(self, message, size=10.6, color=INK):
        style = ParagraphStyle("body", fontName="Helvetica", fontSize=size,
                               leading=size * 1.34, textColor=HexColor(color))
        block = Paragraph(message, style)
        _, height = block.wrap(W, 720)
        self.y += height
        block.drawOn(self.c, LEFT, HEIGHT - self.y)
        self.y += 9

    def heading(self, message):
        self.text(LEFT, self.y + 16, message, 14, TEAL, True)
        self.y += 24

    def table(self, headers, rows, widths, highlight=(), step=20, left=1):
        assert sum(widths) == W
        for index, row in enumerate([headers, *rows]):
            header = index == 0
            focus = index - 1 in highlight
            bg = INK if header else LIGHT if focus else "#F1F5F7" if index % 2 else "#FFFFFF"
            self.box(LEFT, self.y, W, step, bg)
            x = LEFT
            for j, (label, width) in enumerate(zip(row, widths, strict=True)):
                right = j >= left
                self.text(x + (width - 7 if right else 7), self.y + step / 2 + 3.4, label,
                          9.5 if header else 10, "#FFFFFF" if header else INK,
                          header or focus, right)
                x += width
            self.y += step
        self.y += 9

    def finish(self):
        if self.y > 747:
            raise ValueError(f"Page overflow at {self.y}")
        self.c.showPage()


def signal_matrix(page, signals):
    for i, (name, field) in enumerate([("Spearman", None), ("Quote / RPM", "quote_signal_rpm"),
                                       ("Quote / miles", "quote_signal_distance"),
                                       ("Index / RPM", "market_index_rpm"),
                                       ("Index / miles", "market_index_distance")]):
        page.text(LEFT, page.y + 13, name, 9.4, INK, True)
        for j, row in signals.iterrows():
            x = 138 + j * 36
            value = row[field] if field else None
            if field is None:
                txt, bg, fg = pd.Timestamp(row.month + "-01").strftime("%b"), INK, "#FFFFFF"
            elif pd.isna(value):
                txt, bg, fg = "n/a", "#F1F5F7", GREY
            else:
                txt = f"{value:+.2f}" if abs(value) >= .005 else "0.00"
                bg, fg = (LIGHT, TEAL) if value > .5 else (
                    ("#FBE6DB", RUST) if value < -.5 else ("#F1F5F7", INK))
            page.box(x, page.y, 35, 18, bg)
            page.text(x + 30, page.y + 12.5, txt, 8.6, fg, right=True)
        page.y += 19
    page.y += 7


def overview(canvas, out, scores, signals):
    data = json.loads((out / "audit.json").read_text())
    a, b = data["development"], data["future"]
    stats = pd.read_csv(out / "development_ranges.csv", index_col=0)
    pool = scores.query("stage == 'pooled'").set_index("model")
    last = scores.query("stage == 'diagnostic'").set_index("model")
    p = Page(canvas, 1, "Data audit", "Forecasting the posted price per load")
    p.paragraph(f"I forecast total posted rates in US dollars for {b['rows']:,} November and December loads. "
                f"Giving recent loads more weight reduced mean absolute error (MAE) by "
                f"<b>{dollars(pool.loc[ORIGINAL,'mae'] - pool.loc[MAIN,'mae'])}</b> per load on the original "
                f"folds and <b>{dollars(last.loc[ORIGINAL,'mae'] - last.loc[MAIN,'mae'])}</b> on the previously "
                "examined September-October window. Underpricing remains a risk.", 11.6)
    p.heading("Coverage and data quality")
    p.table(["2025 window", "Loads", "Days", "Missing wt.", "Negative wt.", "Missing index"],
            [[name, f"{r['rows']:,}", str(r["days"]), str(r["missing_weight"]),
              str(r["negative"]), str(r["missing_market"])]
             for name, r in [("Jan 1 - Oct 31", a), ("Nov 1 - Dec 31", b)]],
            [118, 68, 51, 90, 92, 105])
    p.paragraph("Every date is present. IDs are unique, the two sets are disjoint and the template matches "
                "one to one. No duplicate feature rows or same-city trips appeared. I flagged nonpositive "
                "weights, set them to missing and let the trees route missing weights and indices. "
                "I kept every load.")
    p.paragraph(f"<b>Tails.</b> Prices span {dollars(stats.loc['posted_rate','min'])} to "
                f"{dollars(stats.loc['posted_rate','max'])}. Dollars per mile (RPM) range from "
                f"{dollars(stats.loc['rpm','min'])} to {dollars(stats.loc['rpm','max'])}. "
                f"{a['low']} loads fall below $1 per mile. Of {a['high']} above $8, {a['high_long']} "
                "exceed 1,000 miles, so short trips alone cannot explain the tail. Without evidence "
                "of incorrect labels, I used absolute loss and retained extremes in every metric.")
    p.paragraph(f"<b>Geography.</b> Each of {data['joint_locations']} cities has one supplied coordinate pair. "
                f"No distance falls below the great-circle estimate. Of {a['over_double'] + b['over_double']} "
                f"above twice that estimate, {a['double_at_floor'] + b['double_at_floor']} are at the 70-mile minimum. "
                f"The final set adds {len(data['new_cities'])} cities. {data['new_endpoint']:,} loads "
                f"({data['new_endpoint']/b['rows']:.1%}) touch a new city and {data['unseen_lane']:,} "
                "use an unseen directional lane, including those new cities.")
    p.heading("The quote signal repeatedly reverses direction")
    signal_matrix(p, signals)
    p.paragraph("Each cell is a within-month rank correlation on available pairs. Shading highlights "
                "magnitudes above 0.50. November and December have no labels.", 9.5, GREY)
    p.paragraph("The quote relationship collapses in August and flips again between September and "
                "October. Its distance correlation is near zero in the final inputs. I excluded quotes. "
                "The market index has a weak positive monthly link with RPM and little link with distance. "
                "Neither pattern establishes the future price relationship.")
    future = pd.read_csv(out / "future_ranges.csv", index_col=0)
    p.heading("What changes in the forecast inputs")
    p.paragraph(f"Median distance is similar at {stats.loc['distance','50%']:,.1f} versus "
                f"{future.loc['distance','50%']:,.1f} miles. The median market index shifts from "
                f"{stats.loc['market_index','50%']:.3f} to {future.loc['market_index','50%']:.3f}. "
                f"Missing index values rise from {a['missing_market']/a['rows']:.1%} to "
                f"{b['missing_market']/b['rows']:.1%}. Both changes warrant caution when carrying "
                "historical error estimates forward.")
    p.finish()


def score_table(p, frame, labels, highlight):
    rows = []
    for name, label in labels:
        r = frame.loc[name]
        rows.append([label, f"{r.mae:.2f}", f"{r.rmse:.2f}", f"{r.wape:.2%}", f"{r.bias:+.2f}"])
    p.table(["Model", "MAE ($)", "RMSE ($)", "WAPE", "Bias ($)"], rows,
            [208, 79, 83, 75, 79], highlight)


def comparison(canvas, scores):
    p = Page(canvas, 2, "Model selection", "A small gain across three forward tests")
    p.paragraph("Training expands from January 1 through the day before each two-month forecast, "
                "matching the final horizon. Each day stays intact. Category levels, coordinate lookups "
                "and trees use training rows alone. No IDs, positions or target encodings enter the model.")
    p.heading("Dollar MAE by forecast window")
    rows = []
    for _, group in scores.query("stage == 'selection'").groupby("test_from"):
        g = group.set_index("model")
        r = group.iloc[0]
        def fmt(d):
            return pd.Timestamp(d).strftime("%b %d")
        rows.append([fmt(r.train_to), f"{int(r.train_n):,}", fmt(r.test_from) + " - " + fmt(r.test_to),
                     f"{r.n:,}", *[f"{g.loc[k,'mae']:.2f}" for k in ("baseline", CHART, ORIGINAL, MAIN)]])
    p.table(["Train to", "Train n", "Test dates", "Test n", "Baseline", "RPM", "Index v1", "Index v2"],
            rows, [56, 55, 96, 55, 66, 58, 69, 69])
    p.paragraph("<b>Baseline.</b> Multiply miles by the training median RPM for equipment and mileage band. "
                "Fall back to the equipment median, then the global median. Bands start at 0, 250, 500, "
                "1,000 and 1,500 miles.")
    p.paragraph(f"<b>LightGBM.</b> I used absolute loss, {ROUNDS} CPU rounds, "
                f"{PARAMS['num_leaves']} leaves and learning rate {PARAMS['learning_rate']}. "
                "Trees capture nonlinear effects of distance, equipment, weight, weekday, cities, supplied "
                "coordinates and directional differences. RPM predictions are multiplied by miles.")
    p.paragraph("<b>One change.</b> Both index models add the market index to plain RPM features. "
                "V2 halves each training load's weight every 30 calendar days back from the latest "
                "training date. Recent prices can better reflect changing conditions while all loads "
                "still contribute. The monthly half-life is a practical assumption. I did no half-life "
                "search or dollar correction.")
    pool = scores.query("stage == 'pooled'").set_index("model")
    p.heading(f"Pooled selection results   /   {pool.loc[MAIN,'n']:,} loads")
    score_table(p, pool, [("baseline", "Median RPM baseline"), ("direct", "Direct dollars"),
                          (CHART, "RPM, chart inputs"), ("quote", "RPM + quote"),
                          ("direct_market", "Direct dollars + index"),
                          (ORIGINAL, "RPM + index, v1"), (MAIN, "RPM + index, recent v2")], [6])
    p.paragraph("V1 had the lowest pooled MAE among the original models. V2 improved every original "
                "fold and had the lowest pooled MAE overall. The pool counts each March-August load "
                "once. All evaluation metrics give each load equal weight. No ranking metric was supplied.")
    p.paragraph("MAE averages absolute errors. RMSE is the square root of mean squared errors. "
                "WAPE divides total absolute error by total absolute actual dollars. Bias averages "
                "forecast minus actual. All except WAPE are dollars per load.", 9.8, GREY)
    p.finish()


def error_analysis(canvas, scores, signals, groups):
    p = Page(canvas, 3, "Retrospective diagnostic", "September and October still show bias")
    h = scores.query("stage == 'diagnostic'").set_index("model")
    p.paragraph(f"I trained on {int(h.loc[MAIN,'train_n']):,} January-August loads and evaluated "
                f"{h.loc[MAIN,'n']:,} September-October loads. After v1 results revealed drift, an independent "
                "review explored recency weighting, elapsed time and robust additive models. This motivated "
                "v2. No fresh labeled holdout remains.")
    score_table(p, h, [("baseline", "Median RPM baseline"), (ORIGINAL, "RPM + index, v1"),
                       (MAIN, "RPM + index, recent v2"), (CHART, "Plain RPM, chart model")], [3])
    aug, sep = signals.iloc[7], signals.iloc[8]
    p.paragraph(f"The median market index fell from {aug.market_index_median:.3f} in August to "
                f"{sep.market_index_median:.3f} in September while median RPM rose from "
                f"{dollars(aug.rpm_median)} to {dollars(sep.rpm_median)}. V2 still underpriced by "
                f"{dollars(-h.loc[MAIN,'bias'])} on average. Plain RPM led here but performed worse "
                "across the original folds. This single window cannot establish a lasting advantage.")
    p.heading("MAE by group and signed bias for v2")
    lookup = groups.query("stage == 'diagnostic'").set_index(["group", "model"])
    rows = []
    for label, keys in [("Month", ["Sep", "Oct"]), ("Equipment", ["Dry Van", "Flatbed", "Reefer"]),
                        ("Miles", BANDS), ("Direction", ["seen lane", "new lane"])]:
        for i, key in enumerate(keys):
            r = lookup.loc[(key, MAIN)]
            errors = [f"{lookup.loc[(key, model),'mae']:.2f}"
                      for model in ("baseline", CHART, ORIGINAL, MAIN)]
            rows.append([label if i == 0 else "", key, f"{r.n:,}", *errors, f"{r.bias:+.2f}"])
    p.table(["Slice", "Group", "Loads", "Base $", "RPM $", "V1 $", "V2 $", "V2 bias $"], rows,
            [76, 80, 52, 62, 60, 59, 59, 76], [9], step=17, left=2)
    p.paragraph("V2 dollar errors grow with mileage. "
                "All equipment groups show negative bias. Too few new lanes appear here to establish "
                "reliability, and no natural evaluation window contains an unseen city.")
    p.heading("Separate test with four cities removed")
    s = scores.query("stage == 'stress'").set_index("model")
    p.paragraph(f"I removed Albany, Dallas, Fresno and Tampa from both endpoints in January-June "
                f"({int(s.loc[MAIN,'train_n']):,} loads left). On {s.loc[MAIN,'n']:,} July-August "
                f"loads touching these cities, MAE was <b>{dollars(s.loc[MAIN,'mae'])}</b> for v2, "
                f"{dollars(s.loc[ORIGINAL,'mae'])} for v1 and "
                f"{dollars(s.loc['baseline','mae'])} for the baseline. Unseen categories follow "
                "missing-value paths while supplied geography stays available. Four cities are only a "
                "small proxy for the final routes.")
    p.finish()


def december(canvas, out, scores):
    p = Page(canvas, 4, "Final inference", "December on a fixed lane")
    chart = pd.read_csv(out / "data" / "december_chart_inputs.csv")
    values = chart.predicted_rate
    p.paragraph("Lexington to Fort Wayne   /   360 miles   /   Dry Van   /   32,000 lb", 12, TEAL)
    p.paragraph("The chart file lacks the index, quote, ID and coordinates. I kept the original unweighted "
                "RPM model using city names, miles, equipment, weight and date. Each fit recovers city "
                "coordinates from the training medians across both endpoints. No index is imputed.")
    path = out / "scorer_results" / "candidate_december.png"
    # Use the pixel data for the PDF resource ID so output paths do not change it.
    image = ImageReader(str(path))
    width, pixels = image.getSize()
    height = W * pixels / width
    p.y += height + 5
    p.c.drawImage(image, LEFT, HEIGHT - p.y, width=W, height=height)
    p.y += 8
    p.paragraph(f"Original scorer output. All {len(chart)} points are model estimates, with no observed "
                "December prices or smoothing.", 9.5, GREY)
    dates = pd.to_datetime(chart.date)
    low = dates[values.idxmin()].day_name()
    high = dates[values.idxmax()].day_name()
    p.heading("Why the pattern repeats")
    p.paragraph(f"Predictions range from <b>{dollars(values.min())} on {low}s</b> to "
                f"<b>{dollars(values.max())} on {high}s</b>. Weekday is the only changing feature. "
                "The cycle reflects historical weekday differences under fixed inputs. It cannot "
                "estimate a holiday shock or a change in market conditions.")
    pool = scores.query("stage == 'pooled'").set_index("model")
    final = scores.query("stage == 'diagnostic'").set_index("model")
    p.paragraph(f"With the same six fields at prediction time, the companion achieved "
                f"{dollars(pool.loc[CHART,'mae'])} pooled MAE and {dollars(final.loc[CHART,'mae'])} "
                "September-October MAE across historical routes. These estimates do not measure error for this "
                "one lane in December.")
    p.heading("Sensitivity to shifting the forecast by one month")
    shifted = pd.read_csv(out / "sensitivity.csv")
    pairs = []
    for _, g in shifted.groupby("test_from"):
        a = g.set_index("model").mae
        start, end = pd.to_datetime(g.iloc[0][["test_from", "test_to"]])
        pairs.append(f"{dollars(a[ORIGINAL])} to {dollars(a[MAIN])} in {start:%b}-{end:%b}")
    p.paragraph("With training starting January 1, MAE fell from " + ", from ".join(pairs[:-1]) +
                " and from " + pairs[-1] + ". These checks overlap the original windows and include "
                "September. I kept them separate from the pool because they reuse observations.")
    p.heading("What the final file assumes")
    n = len(pd.read_csv(out / "validation_predictions.csv"))
    p.paragraph(f"For the {n:,} final loads I refit the recency-weighted index model on all January-October rows "
                "and joined forecasts to the template by unique ID. This assumes the supplied index, "
                "where present, and load details are available when quoting. Its timing needs confirmation "
                "before deployment. I would monitor signed errors by month and mileage and compare "
                "against the no-index model as new labels arrive.")
    p.paragraph("The scorer validates both files and generates the figure. Final accuracy remains unknown.",
                10, GREY)
    p.finish()


def render(out):
    scores = pd.read_csv(out / "metrics.csv")
    signals = pd.read_csv(out / "signals.csv")
    canvas = Canvas(str(out / "freight_rate_report.pdf"), pagesize=(612, HEIGHT), invariant=1)
    canvas.setTitle("Freight rate prediction | Forward validation and December estimates")
    canvas.setAuthor("Salar Rahnama")
    overview(canvas, out, scores, signals)
    comparison(canvas, scores)
    error_analysis(canvas, scores, signals, pd.read_csv(out / "slices.csv"))
    december(canvas, out, scores)
    canvas.save()
