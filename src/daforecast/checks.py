"""Checks on the real data: what was known at the cut-off, that every feed sits on the right clock,
and what the neighbours' weather does to the GB price.

The feeds use different clocks (UTC, UK time, period-ending stamps) and the auction day is CET. A one-hour
slip would quietly worsen the model; price_against_demand and solar_noon would show it.
"""
import numpy as np
import pandas as pd

from .timeutil import UK_TZ, cutoff_for


def runs_for_hour(runs, hour, cutoff_local):
    """Every forecast run for one delivery hour, from a source table such as src["demand"].

    `used` marks the run the features take: the latest published by the cut-off.
    """
    hour = pd.Timestamp(hour)
    table = runs[runs["valid_time"] == hour].sort_values("publish_time").copy()
    cutoff = cutoff_for(table["valid_time"], cutoff_local)
    table["published_uk"] = table["publish_time"].dt.tz_convert(UK_TZ).dt.strftime("%a %d %b %H:%M")
    table["before_cutoff"] = table["publish_time"] <= cutoff
    table["used"] = table["publish_time"] == table.loc[table["before_cutoff"], "publish_time"].max()
    return table.drop(columns=["valid_time", "publish_time"]).reset_index(drop=True)


def feed_ages(x):
    """Median age in hours, at the cut-off, of the data behind each feature group. Below zero would be a leak."""
    ages = {col[4:]: (x["cutoff"] - x[col]).dt.total_seconds().median() / 3600
            for col in x.columns if col.startswith("pub_")}
    return pd.Series(ages, name="hours_old_at_cutoff").round(1).sort_values()


def price_against_demand(x):
    """Correlation of the within-day price shape with residual demand moved by -1, 0 and +1 hours.

    If prices and forecasts are on the same clock, no shift fits best, in winter and in summer alike.
    A price table that was really on UK local time would fit best one hour off in summer.
    """
    data = x.dropna(subset=["price", "residual_demand"])
    day = data["delivery_date"]
    price = data["price"] - data.groupby(day)["price"].transform("mean")
    demand = data["residual_demand"] - data.groupby(day)["residual_demand"].transform("mean")
    rows = {}
    for season, months in (("winter (GMT)", [11, 12, 1, 2]), ("summer (BST)", [5, 6, 7, 8])):
        keep = data["month"].isin(months)
        rows[season] = {f"demand {shift:+d} h": price[keep].corr(demand.shift(-shift)[keep]) for shift in (-1, 0, 1)}
    return pd.DataFrame(rows).T.round(3)


def profile_centre(hours_utc, values):
    """Output-weighted mean time of day, in UTC hours. For solar this should be solar noon."""
    return np.average(hours_utc, weights=values)


def solar_noon(src, cfg):
    """Centre of the average daily solar profile in each solar feed, beside true solar noon (UTC hours).

    Solar noon is 12:00 UTC minus four minutes for every degree of longitude east.
    """
    rows = {}
    embedded = src["embedded"].sort_values("publish_time").drop_duplicates("valid_time", keep="last")
    mid_period = embedded["valid_time"].dt.hour + embedded["valid_time"].dt.minute / 60 + 0.25
    rows["GB embedded solar (NESO)"] = {"centre of profile": profile_centre(mid_period, embedded["emb_solar"]),
                                        "solar noon": 12 + 1.5 / 15}        # GB solar sits around 1.5 degrees west
    sites = src["weather"][src["weather"]["kind"] == "renewable"].dropna(subset=["radiation"])
    for country, places in cfg["renewable_points"].items():
        one = sites[(sites["country"] == country) & (sites["point"] == 0)]
        longitude = places[0][1]
        centre = profile_centre(one["valid_time"].dt.hour + 0.5, one["radiation"])
        rows[f"{country} radiation (Open-Meteo)"] = {"centre of profile": centre, "solar noon": 12 - longitude / 15}
    return pd.DataFrame(rows).T.round(2)


WINTER = [10, 11, 12, 1, 2, 3]


def neighbours_effect(x, generation, months=WINTER):
    """What a cold, still continent does to the GB price. x needs the anomaly columns.

    Hours of the given months (winter half-year by default) are cut into thirds by the neighbours' heating
    need and by their wind and solar against normal. Each hour carries its price, the actual net imports
    and `premium`: the price less the usual price for the same GB gas need.
    """
    needed = ["price", "clean_ref", "eu_heating", "anom_eu", "ccgt_utilisation"]
    hours = x[x["month"].isin(months)].dropna(subset=needed)
    ratio = hours["price"] / hours["clean_ref"]
    gas_need_band = pd.qcut(hours["ccgt_utilisation"], 20, duplicates="drop")
    usual = ratio.groupby(gas_need_band, observed=True).transform("median")
    return pd.DataFrame({
        "temperature": pd.qcut(hours["eu_heating"], 3, labels=["mild", "normal", "cold"]),
        "wind_and_sun": pd.qcut(hours["anom_eu"], 3, labels=["low", "normal", "high"]),
        "regime": hours["regime"],
        "price": hours["price"],
        "premium": (ratio - usual) * hours["clean_ref"],
        "net_imports": generation.set_index("valid_time")["net_imports"].reindex(hours.index)})


def neighbours_summary(table, column="premium"):
    """Mean of one column of neighbours_effect in each of the nine boxes: rows are the neighbours'
    temperature, columns their wind and solar."""
    return table.groupby(["temperature", "wind_and_sun"], observed=True)[column].mean().unstack().round(1)
