"""Loads every input the feature builder needs, from the cache where it can."""
from pathlib import Path

import pandas as pd

from . import elexon, entsoe, europe, fuel, neso, target, weather
from .cache import cached

# source: (cache file, download function, columns that identify a row)
FEEDS = {
    "price": ("price_n2ex", target.fetch_n2ex, ["valid_time"]),
    "demand": ("demand_forecast", elexon.fetch_demand_forecast, ["valid_time", "publish_time"]),
    "wind": ("wind_forecast", elexon.fetch_wind_forecast, ["valid_time", "publish_time"]),
    "generation": ("generation", elexon.fetch_generation, ["valid_time"]),
    "embedded": ("embedded_forecast", neso.fetch_embedded_forecast, ["valid_time", "publish_time"]),
    "wind_capacity": ("wind_capacity", neso.fetch_wind_capacity, ["valid_time"]),
    "gas": ("gas_sap", fuel.fetch_sap, ["valid_time"]),
    "eu_price": ("eu_price", europe.fetch_eu_prices, ["valid_time"]),
}


def load_sources(cfg, end=None, refresh=False):
    """Dict of frames, one per source, from history_start to `end` (default: tomorrow).

    The first call downloads about three years (about 15 minutes, mostly the NESO one-request-a-second limit);
    later calls fetch only the new days. `refresh` downloads the last few days again, which a live forecast
    needs because this morning's runs were not there when the cache was last filled. A source that cannot be
    reached is read from the cache as it stands, with a warning."""
    start = pd.Timestamp(cfg["history_start"])
    if end is None:
        end = pd.Timestamp.now().normalize() + pd.Timedelta(days=1)
    cache_dir = Path(cfg["root"]) / "data" / "cache"

    src = {}
    for name, (file_name, fetch, key) in FEEDS.items():
        if name == "price" and cfg["target_source"] == "csv":
            src[name] = target.read_csv_target(Path(cfg["root"]) / cfg["target_csv"])
        else:
            src[name] = cached(file_name, fetch, start, end, cache_dir, key, refresh)
    src["fuel"] = fuel.load_fuel(src.pop("gas"), cfg)

    def fetch_weather(a, b):
        """The weather download with the config filled in, in the shape cached() expects."""
        return weather.fetch_weather(a, b, cfg)
    src["weather"] = cached("weather_" + cfg["weather_lead"], fetch_weather, start, end, cache_dir,
                            ["valid_time", "kind", "country", "point"], refresh)

    holidays_file = cache_dir / "bank_holidays.parquet"
    if not holidays_file.exists():
        weather.fetch_bank_holidays().to_parquet(holidays_file, index=False)
    src["holidays"] = pd.read_parquet(holidays_file)
    if cfg.get("capacity_auctions"):
        src["capacity"] = load_capacity(cfg, start, end, cache_dir, refresh)
    return src


def load_capacity(cfg, start, end, cache_dir, refresh):
    """The interconnector capacity auction results, with the time each became public. Needs a key, so it is read
    only when capacity_auctions is on. If ENTSO-E cannot be reached the cached results are used, with a warning."""
    token = entsoe.read_token(cfg["root"])
    if token is None:
        raise RuntimeError("capacity_auctions is on in config.yaml but there is no ENTSOE_TOKEN in the "
                           "environment or in .env. Add the key, or turn capacity_auctions off.")

    def fetch_capacity(a, b):
        """The ENTSO-E download with the key filled in, in the shape cached() expects."""
        return entsoe.fetch_capacity(a, b, token)
    try:
        raw = cached("capacity_auctions", fetch_capacity, start, end, cache_dir, entsoe.KEY, refresh)
    except RuntimeError as problem:
        file = cache_dir / "capacity_auctions.parquet"
        if not file.exists():
            raise
        print(f"WARNING: {problem}; using the capacity auction results already in the cache")
        raw = pd.read_parquet(file)
    return entsoe.add_result_time(raw, cfg["capacity_result_time"])


def summary(src):
    """Rows, date range and columns of each source."""
    rows = {}
    for name, df in src.items():
        when = df["valid_time"] if "valid_time" in df else pd.to_datetime(df["date"])
        rows[name] = {"rows": len(df), "from": when.min().date(), "to": when.max().date(),
                      "columns": ", ".join(c for c in df.columns if c not in ("valid_time", "publish_time"))}
    return pd.DataFrame(rows).T
