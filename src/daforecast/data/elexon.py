"""Elexon Insights API (open, no key): demand forecast, wind forecast, generation by fuel."""
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .cache import chunks, get

BASE = "https://data.elexon.co.uk/bmrs/api/v1"
PARALLEL = 6        # requests in flight at once


def iso(t):
    """A time in the format the Elexon API takes."""
    return pd.Timestamp(t).strftime("%Y-%m-%dT%H:%MZ")


def fetch_demand_forecast(start, end):
    """NESO national demand forecast (dataset NDF), half-hourly, from the morning runs.

    The day-ahead run (08:45 UK) covers 05:00 next day to 05:00 the day after; earlier runs reach 05:00 next
    day. Together they cover the delivery day, so only runs published 05:00 to 10:00 UTC are downloaded.
    National demand is net of embedded wind and solar."""
    def one_morning(day):
        """National rows of the runs published on one morning."""
        params = {"publishDateTimeFrom": iso(day + pd.Timedelta(hours=5)),
                  "publishDateTimeTo": iso(day + pd.Timedelta(hours=10)), "format": "json"}
        rows = get(f"{BASE}/datasets/NDF", params).json().get("data", [])
        return [r for r in rows if r.get("boundary") == "N"]        # N = national

    days = pd.date_range(start - pd.Timedelta(days=2), end, freq="D")
    with ThreadPoolExecutor(PARALLEL) as pool:
        rows = [r for part in pool.map(one_morning, days) for r in part]
    df = pd.DataFrame(rows)
    return pd.DataFrame({"valid_time": pd.to_datetime(df["startTime"], utc=True),
                         "publish_time": pd.to_datetime(df["publishTime"], utc=True),
                         "demand": df["demand"].astype(float)})


def fetch_wind_forecast(start, end):
    """NESO transmission wind forecast (dataset WINDFOR), hourly, every run, reaching about three days ahead.
    The feature builder picks the last run published before the cut-off."""
    def one_week(window):
        """Every run published in one week."""
        params = {"publishDateTimeFrom": iso(window[0]), "publishDateTimeTo": iso(window[1])}
        return get(f"{BASE}/datasets/WINDFOR/stream", params).json()

    weeks = chunks(start - pd.Timedelta(days=3), end, 7)
    with ThreadPoolExecutor(PARALLEL) as pool:
        rows = [r for part in pool.map(one_week, weeks) for r in part]
    df = pd.DataFrame(rows)
    return pd.DataFrame({"valid_time": pd.to_datetime(df["startTime"], utc=True),
                         "publish_time": pd.to_datetime(df["publishTime"], utc=True),
                         "wind": df["generation"].astype(float)})


def fetch_generation(start, end):
    """Actual generation by fuel (dataset FUELHH) as hourly averages in MW: nuclear, mustrun (biomass +
    run-of-river hydro), ccgt and net_imports (all interconnectors, imports positive). The model only uses it
    two days late; publish_time is two hours after the hour, slower than Elexon really is."""
    def one_week(window):
        """One week of half-hourly generation, every fuel."""
        last_day = window[1] - pd.Timedelta(days=1)
        params = {"settlementDateFrom": str(window[0].date()), "settlementDateTo": str(last_day.date())}
        return get(f"{BASE}/datasets/FUELHH/stream", params).json()

    weeks = chunks(start - pd.Timedelta(days=40), end, 7)       # 40 extra days for the CCGT look-back
    with ThreadPoolExecutor(PARALLEL) as pool:
        rows = [r for part in pool.map(one_week, weeks) for r in part]
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["startTime"], utc=True)

    fuel = df["fuelType"]
    df["group"] = "other"
    df.loc[fuel == "NUCLEAR", "group"] = "nuclear"
    df.loc[fuel.isin(["BIOMASS", "NPSHYD"]), "group"] = "mustrun"
    df.loc[fuel == "CCGT", "group"] = "ccgt"
    df.loc[fuel.str.startswith("INT"), "group"] = "net_imports"

    half_hourly = df.groupby(["time", "group"])["generation"].sum().unstack("group")
    # a handful of half hours come back as zeros or part-filled. GB nuclear has not been under 2 GW,
    # so anything under 1 GW is a hole in the data and is dropped
    half_hourly = half_hourly[half_hourly["nuclear"] > 1000]
    hourly = half_hourly.groupby(half_hourly.index.floor("h")).mean()
    hourly.index.name = "valid_time"
    out = hourly[["nuclear", "mustrun", "ccgt", "net_imports"]].reset_index()
    out["publish_time"] = out["valid_time"] + pd.Timedelta(hours=2)
    return out
