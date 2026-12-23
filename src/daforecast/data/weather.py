"""Weather forecasts as they stood before the cut-off, from Open-Meteo's previous-runs API (open, no key).

For every hour the API serves the forecast issued a fixed number of days earlier; previous_day2 is 48 hours
before. The last delivery hour is 38 hours after the cut-off, so that forecast was always public by then (a
trader has a fresher run, so the backtest is slightly pessimistic). Times are UTC. Radiation is the average
of the hour BEFORE its stamp, so it is moved back one hour onto the hour it describes."""
import time

import pandas as pd

from .cache import chunks, get

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
VARIABLES = {"temperature_2m": "temp", "wind_speed_100m": "wind_speed", "shortwave_radiation": "radiation"}


def fetch_weather(start, end, cfg):
    """Hourly temperature (deg C), 100 m wind speed (m/s) and solar radiation (W/m2) at each point in config.

    kind is "temperature" (city points, GB and the six neighbours) or "renewable" (points where the six
    neighbours have their wind and solar)."""
    lead = cfg["weather_lead"]                                  # e.g. "previous_day2"
    lead_days = int(lead.replace("previous_day", ""))
    points = []
    for kind in ("temperature", "renewable"):
        for country, places in cfg[f"{kind}_points"].items():
            for i, (lat, lon) in enumerate(places):
                points.append((kind, country, i, lat, lon))

    frames = []
    for kind, country, i, lat, lon in points:
        parts = []
        for a, b in chunks(start - pd.Timedelta(days=2), end + pd.Timedelta(days=2), 180):
            params = {"latitude": lat, "longitude": lon, "wind_speed_unit": "ms", "timezone": "UTC",
                      "hourly": ",".join(f"{v}_{lead}" for v in VARIABLES),
                      "start_date": str(a.date()), "end_date": str((b - pd.Timedelta(days=1)).date())}
            hourly = get(URL, params).json()["hourly"]
            part = pd.DataFrame({"valid_time": pd.to_datetime(hourly["time"], utc=True)})
            for api_name, short in VARIABLES.items():
                part[short] = hourly[f"{api_name}_{lead}"]
            parts.append(part)
            time.sleep(0.3)
        f = pd.concat(parts, ignore_index=True).sort_values("valid_time")
        f["radiation"] = f["radiation"].shift(-1)               # stamped at the end of its hour: see the note above
        f["kind"], f["country"], f["point"] = kind, country, i
        frames.append(f)
    out = pd.concat(frames, ignore_index=True)
    # one hour less than the lead, because the radiation value came from the next hour's stamp
    out["publish_time"] = out["valid_time"] - pd.Timedelta(days=lead_days) + pd.Timedelta(hours=1)
    return out.dropna(subset=["temp", "wind_speed", "radiation"], how="all").reset_index(drop=True)


def fetch_bank_holidays():
    """England and Wales bank holidays from gov.uk."""
    events = get("https://www.gov.uk/bank-holidays.json").json()["england-and-wales"]["events"]
    return pd.DataFrame({"date": pd.to_datetime([e["date"] for e in events])})
