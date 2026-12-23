"""The charts: three for the backtest, the one-day chart of predict and compare, and two the notebook uses."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

INK, SOFT_INK, GRID = "#191919", "#666666", "#e7e7e7"
BLUE_GREY_RED = LinearSegmentedColormap.from_list("blue_grey_red", ["#1757ac", "#efefef", "#dc3c3d"])
# the models drawn in the charts. The single-target tree models are in the score table only
COLOUR = {"gbm": "#257de0", "lasso": "#f47230", "similar_days": "#00b894", "naive": "#9a9a9a"}
LABEL = {"gbm": "boosted trees (main model)", "lasso": "Lasso", "similar_days": "similar days", "naive": "naive"}


def tidy(ax, title, ylabel):
    """Shared look: left-aligned title, light grid, no box."""
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylabel(ylabel, color=SOFT_INK)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SOFT_INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")


def plot_week(predictions, model, start, title, ax):
    """Forecast against actual for the seven delivery days from `start`, with the P10 to P90 band."""
    start = pd.Timestamp(start)
    week = predictions[(predictions["model"] == model) & (predictions["delivery_date"] >= start)
                       & (predictions["delivery_date"] < start + pd.Timedelta(days=7))].sort_values("valid_time")
    t = week["valid_time"].dt.tz_convert("Europe/London")
    ax.fill_between(t, week["p10"], week["p90"], color=COLOUR[model], alpha=0.15, linewidth=0, label="P10 to P90")
    ax.plot(t, week["p50"], color=COLOUR[model], linewidth=2, label="forecast (P50)")
    if "actual" in week:           # a forecast that has no result yet is drawn without it
        ax.plot(t, week["actual"], color=INK, linewidth=1.3, label="actual")
    tidy(ax, title, "GBP/MWh")
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=9)


def plot_mae_by_hour(predictions, ax):
    """Mean absolute error by hour of the day, one line per model."""
    error = (predictions["p50"] - predictions["actual"]).abs()
    table = error.groupby([predictions["hour"], predictions["model"]]).mean().unstack("model")
    for model in COLOUR:
        if model in table:
            ax.plot(table.index, table[model], color=COLOUR[model], linewidth=2, label=LABEL[model])
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("hour of day, UK time", color=SOFT_INK)
    ax.set_ylim(bottom=0)
    tidy(ax, "Mean absolute error by hour", "GBP/MWh")
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")


def plot_importance(importance, ax, top=15):
    """The inputs the median model leans on most, as a share of total gain."""
    shares = importance.head(top)[::-1]
    ax.barh(shares.index, shares.values * 100, color=COLOUR["gbm"], height=0.6)
    for y, value in enumerate(shares.values * 100):
        ax.text(value + 0.4, y, f"{value:.0f}%", va="center", fontsize=8.5, color=SOFT_INK)
    ax.set_xlabel("share of total gain, %", color=SOFT_INK)
    tidy(ax, "What the main model uses", "")
    ax.grid(axis="y", visible=False)


def plot_ratio_by(x, column, ax, title, xlabel, bands=20):
    """Price / clean_ref against one input: median and middle half of hours, in equal-count bands.

    For ccgt_utilisation the dashed line is what the stack itself says the ratio should be.
    """
    data = x.dropna(subset=["price", "clean_ref", column])
    ratio = data["price"] / data["clean_ref"]
    band = pd.qcut(data[column], bands, duplicates="drop")
    middle = data[column].groupby(band, observed=True).median()
    by_band = ratio.groupby(band, observed=True)
    ax.fill_between(middle, by_band.quantile(0.25), by_band.quantile(0.75), color=COLOUR["gbm"], alpha=0.15,
                    linewidth=0, label="middle half of hours")
    ax.plot(middle, by_band.median(), color=COLOUR["gbm"], linewidth=2, marker="o", markersize=4, label="median")
    if column == "ccgt_utilisation":
        stack_says = (data["marginal_srmc"] / data["clean_ref"]).groupby(band, observed=True).median()
        ax.plot(middle, stack_says, color=INK, linewidth=1.3, linestyle="--", label="stack cost / clean_ref")
    ax.set_xlabel(xlabel, color=SOFT_INK)
    tidy(ax, title, "price / clean_ref")
    ax.legend(frameon=False, fontsize=9, loc="upper left")


def plot_boxes(summary, ax, title):
    """A table from checks.neighbours_summary as a grid of coloured boxes: red above zero, blue below."""
    limit = float(np.abs(summary.to_numpy()).max())
    ax.imshow(summary.to_numpy(), cmap=BLUE_GREY_RED, vmin=-limit, vmax=limit, aspect="auto")
    for row in range(summary.shape[0]):
        for col in range(summary.shape[1]):
            value = summary.iloc[row, col]
            ax.text(col, row, f"{value:+.1f}", ha="center", va="center", fontsize=11,
                    color="white" if abs(value) > 0.6 * limit else INK)
    ax.set_xticks(range(summary.shape[1]), summary.columns)
    ax.set_yticks(range(summary.shape[0]), summary.index)
    ax.set_xlabel("neighbours' wind and solar against normal", color=SOFT_INK)
    ax.set_ylabel("neighbours' temperature", color=SOFT_INK)
    ax.set_xticks(np.arange(summary.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(summary.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)          # a thin gap between the boxes
    ax.tick_params(which="both", colors=SOFT_INK, length=0)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    for side in ax.spines.values():
        side.set_visible(False)


def best_and_worst_week(predictions, model):
    """The Mondays that start the best-forecast and the worst-forecast full week of one model."""
    pred = predictions[predictions["model"] == model]
    daily_error = (pred["p50"] - pred["actual"]).abs().groupby(pred["delivery_date"]).mean()
    weeks = daily_error.resample("W-MON", label="left", closed="left")
    weekly_error = weeks.mean()[weeks.count() == 7]
    return weekly_error.idxmin(), weekly_error.idxmax()


def save_all(predictions, importance, out_dir, main_model):
    """Write the three charts as PNG files into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    calm, wild = best_and_worst_week(predictions, main_model)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7))
    plot_week(predictions, main_model, calm, f"The best-forecast week (from {calm:%d %b %Y})", axes[0])
    plot_week(predictions, main_model, wild, f"The worst-forecast week (from {wild:%d %b %Y})", axes[1])
    fig.tight_layout()
    fig.savefig(out_dir / "forecast_weeks.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    plot_mae_by_hour(predictions, ax)
    fig.tight_layout()
    fig.savefig(out_dir / "mae_by_hour.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    plot_importance(importance, ax)
    fig.tight_layout()
    fig.savefig(out_dir / "feature_importance.png", dpi=140)
    plt.close(fig)


def plot_day(table, day, title, ax):
    """One delivery day from a table with p10, p50 and p90; the actual price is drawn if present."""
    frame = table.reset_index().assign(model="gbm", delivery_date=pd.Timestamp(day))
    plot_week(frame, "gbm", day, title, ax)


def save_day(table, day, title, out_file):
    """plot_day written to a PNG file, for `daforecast predict` and `daforecast compare`."""
    fig, ax = plt.subplots(figsize=(9, 3.8))
    plot_day(table, day, title, ax)
    fig.tight_layout()
    fig.savefig(out_file, dpi=140)
    plt.close(fig)
