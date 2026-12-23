"""Day-ahead prices of the neighbouring zones, from energy-charts.info (Fraunhofer ISE, CC BY 4.0, no key).

EUR/MWh, hourly until October 2025 and quarter-hourly after, so averaged to hours here. The continental
auction for day D closes at 11:00 UK on D-1, after this forecast is made, so the newest usable prices are
for D-1 (out around midday on D-2). The delivery day is the same CET day as in the GB auction."""
import time

import pandas as pd

from ..timeutil import UK_TZ, delivery_date
from .cache import get

URL = "https://api.energy-charts.info/price"
ZONES = {"FR": "FR", "NL": "NL", "BE": "BE", "DE": "DE-LU", "DK": "DK1", "NO": "NO2"}      # country: bidding zone
RESULT_TIME = "13:00"       # UK time on the day before delivery, by when the result is out


def fetch_eu_prices(start, end):
    """Hourly day-ahead price of each neighbouring zone in EUR/MWh: valid_time, one column per country and
    publish_time. One request per zone."""
    first = (start - pd.Timedelta(days=8)).date()           # a week extra for the seven-day look-back
    columns = []
    for country, zone in ZONES.items():
        data = get(URL, {"bzn": zone, "start": str(first), "end": str(end.date())}).json()
        stamps = pd.to_datetime(data["unix_seconds"], unit="s", utc=True)
        prices = pd.Series(data["price"], index=stamps, dtype=float)
        columns.append(prices.resample("h").mean().rename(country))
        time.sleep(3)           # the API turns away requests that come too fast
    out = pd.concat(columns, axis=1).dropna(how="all").rename_axis("valid_time").reset_index()
    local = delivery_date(out["valid_time"]) - pd.Timedelta(days=1) + pd.Timedelta(RESULT_TIME + ":00")
    out["publish_time"] = local.dt.tz_localize(UK_TZ).dt.tz_convert("UTC")
    return out
