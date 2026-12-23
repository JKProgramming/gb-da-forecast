"""Forecasts one delivery day. This is what runs at the cut-off on the day before (cutoff_local, 09:10)."""
from pathlib import Path

import pandas as pd

from .backtest import fitted_inputs
from .data import target
from .data.sources import load_sources
from .features import build_features, cables_in_time, complete_days
from .models import (MAIN_TARGETS, ExtraTreesModel, GBMQuantileModel, MatchedDaysModel, NaiveModel, SimilarDaysModel,
                     average, blend, night_mix)
from .timeutil import UK_TZ, cutoff_utc, delivery_hours

# feed: (audit column, hours before the cut-off after which it counts as stale)
FEED_MAX_AGE = {
    "demand forecast": ("pub_demand", 6),
    "wind forecast": ("pub_wind", 12),
    "embedded wind and solar forecast": ("pub_embedded", 12),
    "gas price": ("pub_fuel", 96),
    "the neighbours' prices": ("pub_eu_price", 30),
    "weather forecast": ("pub_weather", 72),
    "capacity auction results": ("pub_capacity", 2),       # only there when capacity_auctions is on
}


def stale_feeds(rows, cutoff):
    """Names of the feeds that are missing for any hour of the day or older than expected at the cut-off."""
    stale = []
    for name, (col, max_age_hours) in FEED_MAX_AGE.items():
        if col not in rows:
            continue
        newest = rows[col].max()
        if rows[col].isna().any() or (cutoff - newest) > pd.Timedelta(hours=max_age_hours):
            stale.append(name)
    return stale


def cables_missing(rows, cfg):
    """How many cables expected at the cut-off lack a capacity auction result for some hour. 0 when
    capacity_auctions is off."""
    if not cfg.get("capacity_auctions"):
        return 0
    return int(len(cables_in_time(cfg)) - rows["cap_cables"].fillna(0).min())


def predict_day(day, cfg, src=None):
    """One row per hour of delivery day `day`: P10, P50, P90, the naive and similar-days forecasts as
    cross-checks, and the regime, stack cost and renewable anomaly behind them.

    Trains on the train_window_days before `day` (under a minute). The band is the mean of two tree
    models, one on the price over fuel cost and one on its change from yesterday, with a share of the
    matched days mixed into the first hours of the day. Inputs are what was
    public at the cut-off, so a past day gives the forecast made then. A late feed does not stop the
    run: the last run of it is used and a warning names it. Nor does a download that fails: the copy
    in data/cache is used. The demand run and yesterday's auction result must be there.
    """
    day = pd.Timestamp(day).normalize()
    if src is None:
        src = load_sources(cfg, end=day + pd.Timedelta(days=1), refresh=True)
    x = build_features(src, cfg)

    window = pd.Timedelta(days=cfg["train_window_days"])
    history = complete_days(x)
    train = history[(history["delivery_date"] >= day - window) & (history["delivery_date"] < day)]
    rows = x.reindex(delivery_hours(day))
    rows.index.name = "valid_time"
    if rows["demand"].isna().any() or rows["price_lag_1d"].isna().any():
        raise RuntimeError(f"inputs for {day.date()} are not complete. The day-ahead demand run is published "
                           "at 08:45 UK time on the day before, and yesterday's auction result is needed too.")
    for name in stale_feeds(rows, cutoff_utc(day, cfg["cutoff_local"])):
        print(f"WARNING: {name} is missing or late; the forecast uses the last run it has")
    if cables_missing(rows, cfg):
        print(f"WARNING: {cables_missing(rows, cfg)} of the {len(cables_in_time(cfg))} capacity auction results "
              "expected at the cut-off are not on ENTSO-E; the capacity inputs use the ones that are there")

    train, rows = fitted_inputs(train, rows, cfg)
    views = [GBMQuantileModel(cfg, target_mode).fit(train).predict(rows) for target_mode in MAIN_TARGETS]
    out = average(views)[["p10", "p50", "p90"]]
    if cfg["extra_trees_weight"] > 0:
        out = blend(out, ExtraTreesModel(cfg).fit(train).predict(rows), cfg["extra_trees_weight"])
    if cfg["night_mix_weight"] > 0:
        out = night_mix(out, MatchedDaysModel(cfg).fit(train).predict(rows), rows, cfg)
    out["naive"] = NaiveModel().predict(rows)["p50"]
    out["similar_days"] = SimilarDaysModel(cfg).fit(train).predict(rows)["p50"]
    out["regime"] = rows["regime"]
    out["marginal_srmc"] = rows["marginal_srmc"]
    out["anom_combined"] = rows["anom_combined"]
    out.insert(0, "uk_time", out.index.tz_convert(UK_TZ).strftime("%a %d %b %H:%M"))
    return out.round({"p10": 2, "p50": 2, "p90": 2, "naive": 2, "similar_days": 2, "marginal_srmc": 1,
                      "anom_combined": 2})


def compare_day(day, cfg):
    """The forecast saved by `daforecast predict` with an `actual` column added from the auction result.
    The result is fetched fresh: the cache was last filled before the auction ran."""
    day = pd.Timestamp(day).normalize()
    file = Path(cfg["root"]) / "outputs" / f"forecast_{day.date()}.csv"
    if not file.exists():
        raise RuntimeError(f"there is no saved forecast for {day.date()}. "
                           f"Run `daforecast predict --date {day.date()}` first.")
    table = pd.read_csv(file, index_col="valid_time", parse_dates=True)
    if cfg["target_source"] == "csv":
        prices = target.read_csv_target(Path(cfg["root"]) / cfg["target_csv"])
    else:
        prices = target.fetch_n2ex(day - pd.Timedelta(days=1), day)
    table["actual"] = prices.set_index("valid_time")["price"].reindex(table.index)
    if table["actual"].isna().any():
        raise RuntimeError(f"the auction result for {day.date()} is not published yet "
                           "(it comes out about 10:00 UK time on the day before delivery)")
    return table
