"""What the command line prints, and the pages it writes next to the charts."""
import html
import json
import webbrowser
from pathlib import Path

import pandas as pd
from matplotlib.ticker import MaxNLocator

from .timeutil import UK_TZ

# column of the hourly table: (heading, number format)
FORECAST_COLUMNS = {"p10": ("P10", "{:.1f}"), "p50": ("P50", "{:.1f}"), "p90": ("P90", "{:.1f}"),
                    "naive": ("Naive", "{:.1f}"), "similar_days": ("Similar days", "{:.1f}"),
                    "regime": ("Regime", "{}"), "marginal_srmc": ("Stack cost", "{:.1f}"),
                    "anom_combined": ("Renewable anomaly", "{:+.2f}")}
COMPARE_COLUMNS = {"p10": ("P10", "{:.1f}"), "p50": ("P50", "{:.1f}"), "p90": ("P90", "{:.1f}"),
                   "actual": ("Actual", "{:.1f}"), "miss": ("Miss", "{:+.1f}"), "in_band": ("In band", "{}")}
# column of the scores table: (heading, decimals)
SCORE_COLUMNS = {"mae": ("MAE", 3), "rmae": ("vs naive", 2), "bias": ("Bias", 2), "rank_corr": ("Rank", 2),
                 "top3_bottom3_hit": ("Top/bottom 3", 2), "spread_error": ("Spread error", 1),
                 "coverage": ("Coverage", 2)}
BLUE, INK, SOFT_INK = "#257de0", "#191919", "#666666"

# what the columns mean, printed under the tables and shown on the pages
FORECAST_KEY = [
    "Hours are UK time, each labelled by the hour it starts. P10, P50 and P90 are the low, middle and high "
    "forecast, GBP/MWh.",
    "Naive: the price of the same hour the day before, or a week before for Saturday, Sunday and Monday.",
    "Similar days: the price the most similar past days point to. Naive and Similar days are cross-checks.",
    "Regime: surplus = hardly any gas plant needed, scarcity = nearly all of it, gas = in between.",
    "Stack cost: fuel, carbon and running cost of the gas plant at the margin, GBP/MWh.",
    "Renewable anomaly: GB wind and solar, with the neighbours' counted in, against normal for the month and "
    "hour, in standard deviations. Minus = less than normal.",
]
COMPARE_KEY = ("Hours are UK time, each labelled by the hour it starts. Prices in GBP/MWh. Miss = P50 minus actual. "
               "In band: yes if the actual price was inside P10 to P90.")
SCORE_KEY = [
    "MAE: mean absolute error of P50, GBP/MWh.",
    "vs naive: MAE over the naive model's MAE, so under 1 beats it.",
    "Bias: mean of P50 minus actual, GBP/MWh. Minus = forecasts too low.",
    "Rank: how well the order of each day's hours is forecast (rank correlation, 1 = perfect).",
    "Top/bottom 3: share of each day's three cheapest and three dearest hours that the forecast picked out.",
    "Spread error: mean absolute error of the day's highest minus lowest price, GBP/MWh.",
    "Coverage: share of actual prices inside P10 to P90. An honest band scores 0.80. Empty = the model has no band.",
]

DAYS_KEY = ("One row for each delivery day of the main model, newest first. Hour by hour: the forecast (blue) over the "
            "actual price (black). Each row is stretched to its own highest and lowest price, so it shows the shape "
            "of the day and not its level: hold the pointer over a chart for its range. Averages are in GBP/MWh. "
            "Average miss per hour is the day's mean absolute miss of P50, and its bar is full at {cap:.0f} GBP/MWh "
            "or more.")

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@TITLE@</title>
<style>
body { font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; color: #191919; margin: 28px auto;
       max-width: 940px; padding: 0 16px; }
h1 { font-size: 19px; margin: 0 0 4px; }
h2 { font-size: 16px; margin: 26px 0 4px; }
p { color: #666666; margin: 0 0 14px; font-size: 14px; }
svg, img { width: 100%; height: auto; display: block; }
table { border-collapse: collapse; font-size: 13px; margin: 14px 0 24px; }
th, td { padding: 4px 12px; text-align: right; border-bottom: 1px solid #e7e7e7; white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
.wide { overflow-x: auto; }
.days { max-height: 560px; overflow-y: auto; margin: 0 0 24px; }
.days table { margin: 0; }
.days th { position: sticky; top: 0; background: #ffffff; }
.days td { padding: 3px 12px; vertical-align: middle; }
svg.spark { width: 150px; height: 34px; }
.bar { display: inline-block; width: 70px; height: 6px; margin-right: 10px; background: #e7e7e7; border-radius: 3px;
       vertical-align: middle; }
.bar span { display: block; height: 6px; border-radius: 3px; }
.miss { display: inline-block; width: 3em; }
@media (max-width: 600px) { svg text { font-size: 22px; } }
#tip { position: absolute; display: none; background: #ffffff; border: 1px solid #c2c2c2; border-radius: 4px;
       padding: 7px 10px; font-size: 13px; line-height: 1.5; pointer-events: none; }
</style>
</head>
<body>
<h1>@TITLE@</h1>
<p>@NOTE@</p>
@BODY@
</body>
</html>
"""

HOVER = """<div id="tip"></div>
<script>
var rows = @ROWS@, left = @LEFT@, step = @STEP@, width = @WIDTH@;
var chart = document.getElementById("chart"), tip = document.getElementById("tip");
var marker = document.getElementById("marker");
chart.addEventListener("mousemove", function (event) {
  var box = chart.getBoundingClientRect();
  var x = (event.clientX - box.left) * width / box.width;
  var i = Math.max(0, Math.min(rows.length - 1, Math.round((x - left) / step)));
  var row = rows[i], text = "<b>" + row.hour + "</b><br>P90 " + row.p90 + "<br>P50 " + row.p50 + "<br>P10 " + row.p10;
  if (row.actual !== undefined) { text += "<br>Actual " + row.actual + "<br>Miss " + row.miss; }
  marker.setAttribute("x1", left + i * step);
  marker.setAttribute("x2", left + i * step);
  marker.style.display = "";
  tip.innerHTML = text;
  tip.style.display = "block";
  var tipLeft = event.pageX + 14;
  var pageWidth = document.documentElement.clientWidth;
  if (tipLeft + tip.offsetWidth > pageWidth) { tipLeft = event.pageX - 14 - tip.offsetWidth; }
  tip.style.left = Math.max(0, tipLeft) + "px";
  tip.style.top = (event.pageY + 14) + "px";
});
chart.addEventListener("mouseleave", function () { tip.style.display = "none"; marker.style.display = "none"; });
</script>
"""


def as_text(frame):
    """A table as lines of text: the first column left-aligned, the others right-aligned."""
    rows = [list(frame.columns)] + frame.astype(str).values.tolist()
    widths = [max(len(row[i]) for row in rows) for i in range(len(frame.columns))]
    lines = []
    for row in rows:
        cells = [row[0].ljust(widths[0])] + [cell.rjust(width) for cell, width in zip(row[1:], widths[1:])]
        lines.append("  ".join(cells).rstrip())
    return "\n".join(lines)


def hour_labels(index):
    """The UK clock hour each delivery hour starts at. On the day the clocks go back, labels add BST or GMT."""
    hours = index.tz_convert(UK_TZ)
    labels = hours.strftime("%a %H:%M")
    if labels.has_duplicates:
        labels = hours.strftime("%a %H:%M %Z")
    return pd.Series(labels, index=index)


def hour_rows(table, columns):
    """One row per delivery hour: the UK clock hour, then the named columns formatted as text."""
    out = pd.DataFrame({"Hour": hour_labels(table.index)})
    for column, (heading, number_format) in columns.items():
        out[heading] = table[column].map(number_format.format)
    return out


def with_miss(table):
    """The compare table plus `miss` (P50 minus actual) and `in_band` (actual inside P10 to P90)."""
    inside = (table["actual"] >= table["p10"]) & (table["actual"] <= table["p90"])
    return table.assign(miss=table["p50"] - table["actual"], in_band=inside.map({True: "yes", False: "no"}))


def forecast_text(table, day, made_at, cutoff):
    """The forecast for one delivery day as text: heading, day summary, every hour, column key."""
    hours = table.index.tz_convert(UK_TZ)
    labels = hour_labels(table.index)
    low, high = table["p50"].idxmin(), table["p50"].idxmax()
    end = hours[-1] + pd.Timedelta(hours=1)
    lines = [
        f"GB day-ahead forecast for {day:%A %d %B %Y}",
        f"Delivery {hours[0]:%H:%M %a %d %b} to {end:%H:%M %a %d %b}, UK time. Prices in GBP/MWh.",
        f"Made at {made_at} UK time, using only data published by the cut-off, "
        f"{cutoff.tz_convert(UK_TZ):%H:%M on %a %d %b}.",
        "",
        f"P50 day average   {table['p50'].mean():6.1f}   (the hourly P10s average {table['p10'].mean():.1f}, "
        f"the P90s {table['p90'].mean():.1f})",
        f"P50 lowest hour   {table.loc[low, 'p50']:6.1f}   {labels[low]}",
        f"P50 highest hour  {table.loc[high, 'p50']:6.1f}   {labels[high]}",
        "",
        as_text(hour_rows(table, FORECAST_COLUMNS)),
        "",
    ]
    return "\n".join(lines + FORECAST_KEY)


def compare_text(table, day, result):
    """A saved forecast against the actual price as text. `result` names the actual price, e.g. "N2EX price"."""
    table = with_miss(table)
    naive_miss = (table["naive"] - table["actual"]).abs().mean()
    lines = [
        f"GB day-ahead forecast against the {result}, {day:%A %d %B %Y}",
        f"Forecast made at {table['made_at_uk'].iloc[0]} UK time. Actual = the {result}.",
        COMPARE_KEY,
        "",
        as_text(hour_rows(table, COMPARE_COLUMNS)),
        "",
        f"Mean absolute miss  {table['miss'].abs().mean():6.1f}   (the naive forecast: {naive_miss:.1f})",
        f"Mean miss           {table['miss'].mean():+6.1f}   (plus = forecast above actual)",
        f"Inside P10 to P90   {(table['in_band'] == 'yes').sum():6d}   of {len(table)} hours",
    ]
    return "\n".join(lines)


def scores_table(scores, main):
    """The backtest scores, one row per model, as text."""
    out = pd.DataFrame({"Model": [name + " (main)" if name == main else name for name in scores.index]})
    for column, (heading, decimals) in SCORE_COLUMNS.items():
        out[heading] = ["" if pd.isna(value) else f"{value:.{decimals}f}" for value in scores[column]]
    return out


def window_line(predictions):
    """The test window of a backtest in one line."""
    days = predictions["delivery_date"]
    return (f"Walk-forward backtest, {days.min():%d %b %Y} to {days.max():%d %b %Y} "
            f"({days.nunique()} delivery days). Prices in GBP/MWh.")


def scores_text(scores, predictions, main):
    """The backtest result as text: test window, scores of every model, column key."""
    return "\n".join([window_line(predictions), "", as_text(scores_table(scores, main)), ""] + SCORE_KEY)


def page(title, note, body):
    """A whole HTML page from a title, a line of small print and the body. Nothing is loaded from the web."""
    return PAGE.replace("@TITLE@", html.escape(title)).replace("@NOTE@", html.escape(note)).replace("@BODY@", body)


def small_print(lines):
    """Lines of small print as one paragraph of a page."""
    return "<p>" + "<br>\n".join(html.escape(line) for line in lines) + "</p>\n"


def as_html(frame):
    """A table for a page. On a narrow screen it scrolls sideways inside its own box."""
    return '<div class="wide">' + frame.to_html(index=False, border=0) + "</div>\n"


def day_chart(table):
    """One delivery day as SVG (P10 to P90 band, P50 line, `actual` if present) plus the pointer read-out script."""
    width, height, left, right, top, bottom = 900, 390, 56, 16, 28, 34
    series = ["p10", "p50", "p90"] + (["actual"] if "actual" in table else [])
    ticks = MaxNLocator(6).tick_values(table[series].min().min(), table[series].max().max())
    low, high = ticks[0], ticks[-1]
    step = (width - left - right) / (len(table) - 1)

    def across(i):
        """Pixels from the left edge for hour number i."""
        return left + step * i

    def down(price):
        """Pixels from the top edge for a price."""
        return top + (height - top - bottom) * (high - price) / (high - low)

    def path(column):
        """The points of one line, hour by hour."""
        return " ".join(f"{across(i):.1f},{down(price):.1f}" for i, price in enumerate(table[column]))

    band = path("p90") + " " + " ".join(reversed(path("p10").split(" ")))
    parts = [f'<svg id="chart" viewBox="0 0 {width} {height}" role="img">',
             f'<text x="0" y="12" font-size="12" fill="{SOFT_INK}">GBP/MWh</text>']
    for tick in ticks:
        parts.append(f'<line x1="{left}" x2="{width - right}" y1="{down(tick):.1f}" y2="{down(tick):.1f}" '
                     f'stroke="#e7e7e7"/>')
        parts.append(f'<text x="{left - 8}" y="{down(tick) + 4:.1f}" text-anchor="end" font-size="12" '
                     f'fill="{SOFT_INK}">{tick:g}</text>')
    hours = table.index.tz_convert(UK_TZ)
    for i in range(1, len(table), 3):
        parts.append(f'<text x="{across(i):.1f}" y="{height - 10}" text-anchor="middle" font-size="12" '
                     f'fill="{SOFT_INK}">{hours[i]:%H:%M}</text>')
    parts.append(f'<polygon points="{band}" fill="{BLUE}" fill-opacity="0.15"/>')
    parts.append(f'<polyline points="{path("p50")}" fill="none" stroke="{BLUE}" stroke-width="2.2"/>')
    if "actual" in table:
        parts.append(f'<polyline points="{path("actual")}" fill="none" stroke="{INK}" stroke-width="1.5"/>')
    parts.append(f'<line id="marker" y1="{top}" y2="{height - bottom}" stroke="{SOFT_INK}" stroke-dasharray="3 3" '
                 f'style="display:none"/>')
    parts.append("</svg>")

    # the read-out shows the same text as the table under the chart
    rows = hour_rows(table, {column: (column, "{:.1f}") for column in series}).rename(columns={"Hour": "hour"})
    if "actual" in table:
        rows["miss"] = (table["p50"] - table["actual"]).map("{:+.1f}".format)
    rows = rows.to_dict("records")
    script = (HOVER.replace("@ROWS@", json.dumps(rows)).replace("@LEFT@", str(left))
              .replace("@STEP@", f"{step:.4f}").replace("@WIDTH@", str(width)))
    return "\n".join(parts) + "\n" + script


def day_page(table, title, note):
    """The page for one delivery day: chart, key and hourly table. An `actual` column adds the result and miss."""
    legend = "Blue line: forecast (P50). Shaded: P10 to P90."
    if "actual" in table:
        key = [legend + " Black line: actual price. Move the pointer over the chart for the numbers.", COMPARE_KEY]
        rows = hour_rows(with_miss(table), COMPARE_COLUMNS)
    else:
        key = [legend + " Move the pointer over the chart for the numbers."] + FORECAST_KEY
        rows = hour_rows(table, FORECAST_COLUMNS)
    return page(title, note, day_chart(table) + small_print(key) + as_html(rows))


def sparkline(forecast, actual):
    """One day as a small SVG: the forecast (blue) over the actual price (black), on the day's own scale."""
    width, height, edge = 150, 34, 3
    low, high = min(forecast.min(), actual.min()), max(forecast.max(), actual.max())
    step = (width - 2 * edge) / max(len(forecast) - 1, 1)

    def points(prices):
        """The points of one line, hour by hour."""
        return " ".join(f"{edge + step * i:.1f},{edge + (height - 2 * edge) * (high - price) / ((high - low) or 1):.1f}"
                        for i, price in enumerate(prices))

    return (f'<svg class="spark" viewBox="0 0 {width} {height}" role="img">'
            f'<title>Forecast {forecast.min():.1f} to {forecast.max():.1f}, actual {actual.min():.1f} to '
            f'{actual.max():.1f}</title>'
            f'<polyline points="{points(actual)}" fill="none" stroke="{INK}" stroke-width="1.2"/>'
            f'<polyline points="{points(forecast)}" fill="none" stroke="{BLUE}" stroke-width="1.6"/></svg>')


def days_table(predictions, main):
    """The main model day by day, newest first: a small chart, the two day averages and the average miss."""
    hours = predictions[predictions["model"] == main].sort_values("valid_time")
    hours = hours.assign(miss=(hours["p50"] - hours["actual"]).abs())
    cap = hours.groupby("delivery_date")["miss"].mean().quantile(0.95) or 1.0
    rows = []
    for day, one in reversed(list(hours.groupby("delivery_date"))):
        miss = one["miss"].mean()
        bar = f'<span class="bar"><span style="width:{min(1.0, miss / cap):.0%};background:{BLUE}"></span></span>'
        rows.append(f"<tr><td>{day:%a %d %b %Y}</td><td>{sparkline(one['p50'], one['actual'])}</td>"
                    f"<td>{one['p50'].mean():.1f}</td><td>{one['actual'].mean():.1f}</td>"
                    f'<td>{bar}<span class="miss">{miss:.1f}</span></td></tr>')
    head = ("<tr><th>Delivery day</th><th>Hour by hour</th><th>Forecast, day average</th><th>Actual, day average</th>"
            "<th>Average miss per hour</th></tr>")
    return ("<h2>Day by day</h2>\n" + small_print([DAYS_KEY.format(cap=cap)])
            + '<div class="wide days"><table>' + head + "\n".join(rows) + "</table></div>\n")


def backtest_page(scores, predictions, main, charts):
    """The backtest page: scores table and key, the main model day by day, then the charts, which are the PNG
    files in the same folder."""
    body = as_html(scores_table(scores, main)) + small_print(SCORE_KEY) + days_table(predictions, main)
    body += "\n".join(f'<img src="{html.escape(chart)}" alt="{html.escape(chart)}">' for chart in charts)
    note = window_line(predictions) + " The charts are the PNG files in the same folder as this page."
    return page("GB day-ahead forecast: backtest", note, body)


def show(files):
    """Open each file as a link, normally in the browser."""
    for file in files:
        webbrowser.open(Path(file).resolve().as_uri())
