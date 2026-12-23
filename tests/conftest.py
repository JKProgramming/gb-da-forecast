"""A small made-up data set shaped like the real sources, so the tests need no internet.

Each forecast feed gets one run per day published after the cut-off, carrying the value LATE.
If LATE shows up in the features, something has looked past the cut-off.
"""
import numpy as np
import pandas as pd
import pytest

from daforecast.config import load_config
from daforecast.data.target import add_publish_time
from daforecast.timeutil import delivery_date
from daforecast.features import build_features

LATE = 99_999.0
NEIGHBOURS = ("FR", "NL", "BE", "DE", "DK", "NO")


def uk(day, clock):
    """A UK wall-clock time as a UTC timestamp."""
    return pd.Timestamp(f"{pd.Timestamp(day).date()} {clock}", tz="Europe/London").tz_convert("UTC")


def make_sources(start, end, seed=0):
    """Fake sources for start..end with the same columns that load_sources returns."""
    rng = np.random.default_rng(seed)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    days = pd.date_range(start, end, freq="D")
    hours = pd.date_range(start, end + pd.Timedelta(days=1), freq="h", tz="UTC", inclusive="left")
    n = len(hours)

    price = pd.DataFrame({"valid_time": hours,
                          "price": 80 + 30 * np.sin(np.arange(n) / 3.8) + rng.normal(0, 8, n)})
    price = add_publish_time(price)

    # the neighbours' auction result comes out at 13:00 UK time the day before delivery
    eu_price = pd.DataFrame({"valid_time": hours})
    for country in NEIGHBOURS:
        eu_price[country] = 90 + 30 * np.sin(np.arange(n) / 3.8) + rng.normal(0, 10, n)
    result_out = delivery_date(eu_price["valid_time"]) - pd.Timedelta(days=1) + pd.Timedelta(hours=13)
    eu_price["publish_time"] = result_out.dt.tz_localize("Europe/London").dt.tz_convert("UTC")

    demand, wind, embedded = [], [], []
    for d in days:
        next_day, day_after = d + pd.Timedelta(days=1), d + pd.Timedelta(days=2)
        demand_runs = [
            (uk(d, "08:15"), uk(d, "08:30"), uk(next_day, "05:00"), None),          # this morning's run
            (uk(d, "08:45"), uk(next_day, "05:00"), uk(day_after, "05:00"), None),  # the day-ahead run
            (uk(d, "09:30"), uk(next_day, "05:00"), uk(day_after, "05:00"), LATE),  # revised after the cut-off
        ]
        for published, first, last, value in demand_runs:
            t = pd.date_range(first, last, freq="30min", inclusive="left")
            mw = value if value else 30000 + rng.normal(0, 2000, len(t))
            demand.append(pd.DataFrame({"valid_time": t, "publish_time": published, "demand": mw}))

        for clock, value in (("04:30", None), ("07:30", None), ("09:30", LATE)):
            published = pd.Timestamp(f"{d.date()} {clock}", tz="UTC")
            t = pd.date_range(published.floor("h"), periods=72, freq="h")
            mw = value if value else rng.uniform(1000, 15000, len(t))
            wind.append(pd.DataFrame({"valid_time": t, "publish_time": published, "wind": mw}))

        for clock, value in (("06:12", None), ("07:12", None), ("09:12", LATE)):
            published = pd.Timestamp(f"{d.date()} {clock}", tz="UTC")
            t = pd.date_range(published.floor("h"), periods=128, freq="30min")
            embedded.append(pd.DataFrame({
                "valid_time": t, "publish_time": published,
                "emb_wind": value if value else rng.uniform(500, 5000, len(t)),
                "emb_solar": value if value else rng.uniform(0, 9000, len(t)),
                "emb_wind_cap": 6500.0, "emb_solar_cap": 18000.0}))

    gen_hours = pd.date_range(start - pd.Timedelta(days=45), end + pd.Timedelta(days=1), freq="h", tz="UTC")
    generation = pd.DataFrame({
        "valid_time": gen_hours,
        "nuclear": rng.normal(4500, 200, len(gen_hours)),
        "mustrun": rng.normal(3000, 200, len(gen_hours)),
        "ccgt": rng.uniform(4000, 20000, len(gen_hours)),
        "net_imports": rng.normal(4000, 1500, len(gen_hours)),
    })
    generation["publish_time"] = generation["valid_time"] + pd.Timedelta(hours=2)

    all_days = pd.date_range(start - pd.Timedelta(days=10), end + pd.Timedelta(days=1), freq="D", tz="UTC")
    wind_capacity = pd.DataFrame({"valid_time": all_days, "publish_time": all_days + pd.Timedelta(hours=6),
                                  "wind_cap": 30000.0})
    fuel = pd.DataFrame({"valid_time": all_days, "publish_time": all_days + pd.Timedelta(hours=30),
                         "gas": 30 + rng.normal(0, 1, len(all_days)).cumsum(), "carbon": 68.0})

    weather = []
    wx_hours = pd.date_range(start, end + pd.Timedelta(days=3), freq="h", tz="UTC")
    points = [("temperature", c) for c in ("GB",) + NEIGHBOURS] + [("renewable", c) for c in NEIGHBOURS]
    for kind, country in points:
        weather.append(pd.DataFrame({
            "valid_time": wx_hours, "kind": kind, "country": country, "point": 0,
            "temp": rng.normal(10, 4, len(wx_hours)),
            "wind_speed": rng.uniform(2, 16, len(wx_hours)),
            "radiation": rng.uniform(0, 700, len(wx_hours))}))
    weather = pd.concat(weather, ignore_index=True)
    weather["publish_time"] = weather["valid_time"] - pd.Timedelta(hours=48)

    return {"price": price, "eu_price": eu_price,
            "demand": pd.concat(demand, ignore_index=True),
            "wind": pd.concat(wind, ignore_index=True),
            "embedded": pd.concat(embedded, ignore_index=True),
            "generation": generation, "wind_capacity": wind_capacity, "fuel": fuel, "weather": weather,
            "holidays": pd.DataFrame({"date": [start + pd.Timedelta(days=12)]})}


@pytest.fixture(scope="session")
def cfg():
    """The settings in the repo's config.yaml."""
    return load_config()


@pytest.fixture(scope="session")
def autumn(cfg):
    """Sources and features for five weeks around the 25-hour day, 26 October 2025."""
    src = make_sources("2025-10-06", "2025-11-09")
    return src, build_features(src, cfg)


@pytest.fixture(scope="session")
def spring(cfg):
    """Sources and features for five weeks around the 23-hour day, 30 March 2025."""
    src = make_sources("2025-03-10", "2025-04-13", seed=1)
    return src, build_features(src, cfg)
