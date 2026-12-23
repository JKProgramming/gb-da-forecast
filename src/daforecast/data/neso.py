"""NESO Data Portal (open, NESO Open Data Licence): embedded wind and solar forecast, wind capacity."""
import time

import pandas as pd

from .cache import chunks, get

NESO_SQL = "https://api.neso.energy/api/3/action/datastore_search_sql"
# "Embedded Solar and Wind Forecast Archive <year>" is one table per year. Add each new year here.
EMBEDDED_TABLES = {
    2023: "26c9ef64-ce43-4e22-b984-ef013636aacb",
    2024: "06abd00a-ef6b-488b-9b6d-5e08fdc0c890",
    2025: "fc13df13-2dad-4a1c-b9e3-4569efba4955",
    2026: "31861619-0b86-47ba-bac2-d008a760af54",
}
WIND_CAPACITY_TABLE = "7524ec65-f782-4258-aaf8-5b926c17b966"       # "Historic Day Ahead Wind Forecasts"
# Runs are stamped hh:12. These two are before the cut-off all year; the 08:12 run is after it in summer.
RUN_HOURS = ("06", "07")
HORIZON = pd.Timedelta(hours=64)


def query(sql):
    """Run one SQL query against the NESO Data Portal and return its rows."""
    time.sleep(1.0)             # the portal asks for no more than about one request a second
    return get(NESO_SQL, {"sql": sql}).json()["result"]["records"]


def fetch_embedded_forecast(start, end):
    """NESO's embedded (distribution-connected) wind and solar forecast, half-hourly, MW.

    The archive holds an hourly run of about 13 days; only the 06:12 and 07:12 runs are downloaded and their
    first 64 hours kept, all a day-ahead forecast needs. Forecast_Datetime is taken as UTC; if it is really UK
    time, the summer runs are an hour older than assumed, which is the safe side of the cut-off."""
    run_filter = " OR ".join(f"\"Forecast_Datetime\"::text LIKE '% {h}:%'" for h in RUN_HOURS)
    frames = []
    for a, b in chunks(start - pd.Timedelta(days=2), end, 10):
        # one table per year, so a window that crosses New Year is asked for in two parts
        new_year = pd.Timestamp(b.year, 1, 1)
        parts = [(a, new_year), (new_year, b)] if a < new_year < b else [(a, b)]
        for lo, hi in parts:
            if lo.year not in EMBEDDED_TABLES:
                raise KeyError(f"no embedded forecast table listed for {lo.year}: add it to EMBEDDED_TABLES")
            sql = ('SELECT "DATE_GMT","TIME_GMT","EMBEDDED_WIND_FORECAST","EMBEDDED_WIND_CAPACITY",'
                   '"EMBEDDED_SOLAR_FORECAST","EMBEDDED_SOLAR_CAPACITY","Forecast_Datetime" '
                   f'FROM "{EMBEDDED_TABLES[lo.year]}" '
                   f"WHERE \"Forecast_Datetime\" >= '{lo.date()}' AND \"Forecast_Datetime\" < '{hi.date()}' "
                   f"AND \"DATE_GMT\" <= '{(hi + pd.Timedelta(days=3)).date()}' AND ({run_filter}) LIMIT 32000")
            rows = query(sql)
            if len(rows) == 32000:
                raise RuntimeError("embedded forecast query hit the row limit: use shorter windows")
            if rows:
                frames.append(pd.DataFrame(rows))
    raw = pd.concat(frames, ignore_index=True)

    # TIME_GMT is the END of the half hour
    period_end = pd.to_datetime(raw["DATE_GMT"].str.slice(0, 10) + " " + raw["TIME_GMT"].str.slice(0, 5), utc=True)
    out = pd.DataFrame({
        "valid_time": period_end - pd.Timedelta(minutes=30),
        "publish_time": pd.to_datetime(raw["Forecast_Datetime"], utc=True),
        "emb_wind": pd.to_numeric(raw["EMBEDDED_WIND_FORECAST"], errors="coerce"),
        "emb_solar": pd.to_numeric(raw["EMBEDDED_SOLAR_FORECAST"], errors="coerce"),
        "emb_wind_cap": pd.to_numeric(raw["EMBEDDED_WIND_CAPACITY"], errors="coerce"),
        "emb_solar_cap": pd.to_numeric(raw["EMBEDDED_SOLAR_CAPACITY"], errors="coerce"),
    })
    ahead = out["valid_time"] - out["publish_time"]
    return out[(ahead >= -pd.Timedelta(hours=1)) & (ahead <= HORIZON)].reset_index(drop=True)


def fetch_wind_capacity(start, end):
    """Installed transmission wind capacity by day, MW; only turns the wind forecast into a load factor."""
    first = (start - pd.Timedelta(days=5)).date()
    sql = (f'SELECT DISTINCT "Date","Capacity" FROM "{WIND_CAPACITY_TABLE}" '
           f"WHERE \"Date\" >= '{first}' AND \"Settlement_period\" = 1 ORDER BY \"Date\" LIMIT 10000")
    df = pd.DataFrame(query(sql))
    day = pd.to_datetime(df["Date"], utc=True)
    out = pd.DataFrame({"valid_time": day, "publish_time": day + pd.Timedelta(hours=6),
                        "wind_cap": pd.to_numeric(df["Capacity"], errors="coerce")})
    return out.dropna().drop_duplicates("valid_time", keep="last").reset_index(drop=True)
