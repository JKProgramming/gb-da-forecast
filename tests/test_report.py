"""The text the command line prints and the page it writes for one day."""
import numpy as np
import pandas as pd
import pytest

from daforecast.report import (backtest_page, compare_text, day_page, days_table, forecast_text, scores_table,
                               scores_text)
from daforecast.timeutil import cutoff_utc, delivery_hours

SHORT_DAY, LONG_DAY, NORMAL_DAY = "2025-03-30", "2025-10-26", "2025-06-15"


def forecast_table(day):
    """A made-up forecast for one delivery day in the shape predict_day returns."""
    hours = delivery_hours(pd.Timestamp(day))
    p50 = 60 + 40 * np.sin(np.arange(len(hours)) / 3.0)
    return pd.DataFrame({"p10": p50 - 10, "p50": p50, "p90": p50 + 10, "naive": p50 + 5, "similar_days": p50 - 5,
                         "regime": "gas", "marginal_srmc": 80.0, "anom_combined": 0.25}, index=hours)


@pytest.mark.parametrize("day", [SHORT_DAY, NORMAL_DAY, LONG_DAY])
def test_forecast_text_has_one_line_per_hour(day):
    table = forecast_table(day)
    text = forecast_text(table, pd.Timestamp(day), "2025-01-01 09:12", cutoff_utc(pd.Timestamp(day), "09:10"))
    rows = text.split("\n\n")[-2].splitlines()            # the hourly table; the key comes after it
    assert len(rows) == len(table) + 1          # the heading line and one line for each hour
    assert len({row[:13] for row in rows}) == len(rows)         # no hour label twice, even when the clocks go back
    assert ("BST" in text) == (day == LONG_DAY)
    assert f"{pd.Timestamp(day):%A %d %B %Y}" in text and "by the cut-off, 09:10" in text


def test_compare_text_counts_the_hours_inside_the_band():
    table = forecast_table(NORMAL_DAY).assign(made_at_uk="2025-06-14 09:12")
    table["actual"] = table["p50"] + 4.0        # inside the band in every hour
    table.iloc[:6, table.columns.get_loc("actual")] += 20.0     # and outside it in the first six
    text = compare_text(table, pd.Timestamp(NORMAL_DAY), "N2EX price")
    assert "against the N2EX price, Sunday 15 June 2025" in text
    assert "Inside P10 to P90       18   of 24 hours" in text
    assert "Mean absolute miss     9.0" in text         # (18 x 4 + 6 x 24) / 24
    assert "Mean miss             -9.0" in text         # the forecast was below the actual price


@pytest.mark.parametrize("day", [SHORT_DAY, LONG_DAY])
def test_day_page_stands_alone_and_has_every_hour(day):
    table = forecast_table(day)
    page = day_page(table, "A title", "A note")
    assert page.startswith("<!DOCTYPE html>") and "http" not in page       # nothing loaded from the web
    assert page.count("<tr>") == len(table) and page.count('"hour"') == len(table)
    assert '"actual"' not in page and "Black line" not in page
    with_result = day_page(table.assign(actual=table["p50"] - 3.0), "A title", "A note")
    assert with_result.count('"miss": "+3.0"') == len(table) and "Black line: actual price" in with_result


def two_scores():
    """The scores of a model with a band and of one without, as score_all returns them."""
    return pd.DataFrame({"mae": [11.943, 28.665], "rmae": [0.417, 1.0], "bias": [-0.524, -0.545],
                         "rank_corr": [0.897, 0.782], "top3_bottom3_hit": [0.704, 0.577],
                         "spread_error": [19.624, 35.637], "coverage": [0.812, np.nan]}, index=["gbm", "naive"])


def test_scores_table_names_the_main_model_and_leaves_gaps_empty():
    out = scores_table(two_scores(), "gbm")
    assert list(out["Model"]) == ["gbm (main)", "naive"]
    assert list(out["MAE"]) == ["11.943", "28.665"] and list(out["Coverage"]) == ["0.81", ""]


def two_days():
    """Made-up backtest rows for two delivery days of two models. The main model is 10 too high on the first
    day and 30 too high on the second."""
    parts = []
    for day, miss in (("2026-03-23", 10.0), ("2026-03-24", 30.0)):
        table = forecast_table(day)
        for model, extra in (("gbm", miss), ("naive", 50.0)):
            parts.append(pd.DataFrame({"valid_time": table.index, "model": model, "p50": table["p50"].values + extra,
                                       "actual": table["p50"].values, "delivery_date": pd.Timestamp(day)}))
    return pd.concat(parts, ignore_index=True)


def test_days_table_has_a_row_and_a_small_chart_for_each_day_newest_first():
    out = days_table(two_days(), "gbm")
    assert out.count("<tr><td>") == 2 and out.count('<svg class="spark"') == 2
    assert out.index("Tue 24 Mar 2026") < out.index("Mon 23 Mar 2026")
    assert ">30.0</span>" in out and ">10.0</span>" in out and ">50.0</span>" not in out


def test_backtest_text_and_page_explain_every_column():
    predictions = two_days()
    text = scores_text(two_scores(), predictions, "gbm")
    assert "23 Mar 2026 to 24 Mar 2026 (2 delivery days)" in text
    page = backtest_page(two_scores(), predictions, "gbm", ["forecast_weeks.png"])
    for heading in ["MAE", "vs naive", "Bias", "Rank", "Top/bottom 3", "Spread error", "Coverage"]:
        assert f"\n{heading}: " in text and f"{heading}: " in page
    assert '<img src="forecast_weeks.png"' in page and "http" not in page
