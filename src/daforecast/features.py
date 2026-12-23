"""Builds the model inputs: one row per delivery hour, every value as known at the cut-off.

Only data published by the cut-off on the day before delivery is used, taking the latest run. Each
published feed keeps its publish time in a pub_* column, which check_no_leakage tests at the end of every build.
"""
import numpy as np
import pandas as pd

from .data.entsoe import COUNTRY
from .stack import stack_features
from .timeutil import AUCTION_TZ, UK_TZ, cutoff_for, delivery_date, delivery_hours, same_hour_days_ago

# what the models see; the anomaly columns, the night trend and the neighbours' price forecast are added later,
# because all three are fitted
FEATURES = [
    # GB balance
    "demand", "wind", "emb_wind", "emb_solar", "residual_demand", "residual_rank", "wind_share",
    "residual_change_1d",
    # fuel and stack
    "gas", "carbon", "clean_ref", "nuclear_lag", "mustrun_lag", "net_imports_lag", "ccgt_avail",
    "ccgt_required", "ccgt_utilisation", "marginal_srmc",
    # weather
    "temp_gb", "temp_fr", "temp_eu", "eu_heating", "eu_wind_lf", "eu_solar_lf",
    # price history
    "price_lag_1d", "price_lag_2d", "price_lag_7d", "price_d1_mean", "price_d1_min", "price_d1_max",
    "ratio_lag_1d", "recent_ratio", "recent_gap",
    "last_ratio", "last3_ratio", "last_gap", "evening_drop",
    # the neighbours' prices
    "eu_ratio_lag_1d", "fr_ratio_lag_1d", "gb_premium_lag_1d", "eu_ratio_d1_mean",
    # calendar
    "hour", "weekday", "month", "is_holiday", "is_clock_change",
]
EMBEDDED = ["emb_wind", "emb_solar", "emb_wind_cap", "emb_solar_cap"]
# extra inputs of the tree models when capacity_auctions is on, before the spread of each country
CAPACITY = ["cap_imp", "cap_exp", "cap_spread", "cap_exp_share"]


def latest_before_cutoff(runs, cols, cutoff_local):
    """Latest run published by the cut-off for each period, as hourly means (of half hours) with its publish_time."""
    cutoff = cutoff_for(runs["valid_time"], cutoff_local)
    known = runs[runs["publish_time"] <= cutoff]
    latest = known.sort_values("publish_time").drop_duplicates("valid_time", keep="last")
    hour = latest["valid_time"].dt.floor("h")
    out = latest.groupby(hour)[cols].mean()
    out["publish_time"] = latest.groupby(hour)["publish_time"].max()
    out.index.name = "valid_time"
    return out


def last_known(daily, cutoffs, cols):
    """For each cut-off time, the newest row of a daily table published at or before it."""
    left = pd.DataFrame({"cutoff": cutoffs}).sort_values("cutoff")
    right = daily[["publish_time"] + cols].sort_values("publish_time")
    return pd.merge_asof(left, right, left_on="cutoff", right_on="publish_time").set_index("cutoff")


def take(series, hours, index):
    """Values of `series` at `hours`, relabelled onto `index` (every look-back)."""
    return series.reindex(hours).set_axis(index)


def power_curve(speed):
    """Wind load factor from 100 m wind speed in m/s: zero below 3, cubic to full at 12, shut down from 25."""
    lf = ((speed - 3.0) / 9.0).clip(0, 1) ** 3
    lf[speed >= 25.0] = 0.0
    return lf


def weather_features(weather, cfg):
    """Temperature, heating need and wind and solar load factors. A country is the mean of its points;
    the eu_ columns weight the six neighbours by cfg["country_weights"]."""
    weights = pd.Series(cfg["country_weights"])
    weights = weights / weights.sum()

    cities = weather[weather["kind"] == "temperature"]
    temp = cities.groupby(["valid_time", "country"])["temp"].mean().unstack("country")
    out = pd.DataFrame({"temp_gb": temp["GB"], "temp_fr": temp["FR"]})
    neighbours = temp[weights.index]
    out["temp_eu"] = (neighbours * weights).sum(axis=1, min_count=len(weights))
    # heating need per country, so a mild France cannot hide a freezing Norway
    heating = (cfg["heating_base_temp"] - neighbours).clip(lower=0)
    out["eu_heating"] = (heating * weights).sum(axis=1, min_count=len(weights))

    sites = weather[weather["kind"] == "renewable"].copy()
    sites["wind_lf"] = power_curve(sites["wind_speed"])
    sites["solar_lf"] = (sites["radiation"] / 1000.0).clip(0, 1)
    by_country = sites.groupby(["valid_time", "country"])[["wind_lf", "solar_lf"]].mean()
    for name in ("wind_lf", "solar_lf"):
        table = by_country[name].unstack("country")
        out["eu_" + name] = (table * weights).sum(axis=1, min_count=len(weights))
    out["publish_time"] = weather.groupby("valid_time")["publish_time"].max()
    return out


def add_calendar(x, holidays):
    """Hour on the UK clock, delivery-day weekday, month and holiday flag, and the clock-change flag."""
    x["hour"] = x.index.tz_convert(UK_TZ).hour
    x["weekday"] = x["delivery_date"].dt.weekday
    x["month"] = x["delivery_date"].dt.month
    x["is_holiday"] = x["delivery_date"].isin(holidays["date"]).astype(int)
    hours_in_day = {day: len(delivery_hours(day)) for day in x["delivery_date"].unique()}
    x["hours_in_day"] = x["delivery_date"].map(hours_in_day)
    x["is_clock_change"] = (x["hours_in_day"] != 24).astype(int)
    return x


def add_gb_balance(x, demand, src, cutoff_local):
    """Demand, wind and embedded wind and solar from the latest run before the cut-off."""
    wind = latest_before_cutoff(src["wind"], ["wind"], cutoff_local)
    embedded = latest_before_cutoff(src["embedded"], EMBEDDED, cutoff_local)
    x = x.join(demand.rename(columns={"publish_time": "pub_demand"}))
    x = x.join(wind.rename(columns={"publish_time": "pub_wind"}))
    x = x.join(embedded.rename(columns={"publish_time": "pub_embedded"}))
    # national demand is already net of embedded wind and solar, so only transmission wind comes off
    x["residual_demand"] = x["demand"] - x["wind"]
    x["residual_rank"] = x.groupby("delivery_date")["residual_demand"].rank(pct=True)
    x["wind_share"] = x["wind"] / x["demand"]
    # tighter or looser than the same hour yesterday: lets a model move off yesterday's price when wind changes
    day_before = take(x["residual_demand"], same_hour_days_ago(x.index, 1), x.index)
    x["residual_change_1d"] = x["residual_demand"] - day_before
    return x


def add_fuel(x, src):
    """Gas, carbon and wind capacity: the last value published before each day's cut-off."""
    cutoffs = x["cutoff"].drop_duplicates()
    fuel = last_known(src["fuel"], cutoffs, ["gas", "carbon"]).rename(columns={"publish_time": "pub_fuel"})
    capacity = last_known(src["wind_capacity"], cutoffs, ["wind_cap"])[["wind_cap"]]
    return x.join(fuel, on="cutoff").join(capacity, on="cutoff")


def add_stack(x, src, cfg):
    """Stack inputs from actual generation at the same clock hour two days earlier (the last full day known
    at the cut-off). Available CCGT is the highest CCGT output over the look-back window."""
    gen = src["generation"].set_index("valid_time").sort_index()
    two_days_ago = same_hour_days_ago(x.index, 2)
    for col in ("nuclear", "mustrun", "net_imports"):
        x[col + "_lag"] = take(gen[col], two_days_ago, x.index)
    look_back = f"{cfg['ccgt_avail_lookback_days']}D"
    x["ccgt_avail"] = take(gen["ccgt"].rolling(look_back).max(), two_days_ago, x.index)
    x["pub_generation"] = take(gen["publish_time"], two_days_ago, x.index)
    return x.join(stack_features(x, cfg))


def add_weather(x, src, cfg):
    """Weather forecasts and the three load factors behind the renewable anomaly."""
    weather = weather_features(src["weather"], cfg).rename(columns={"publish_time": "pub_weather"})
    x = x.join(weather)
    capacity = x["wind_cap"] + x["emb_wind_cap"] + x["emb_solar_cap"]
    x["gb_lf"] = (x["wind"] + x["emb_wind"] + x["emb_solar"]) / capacity
    x["gb_solar_lf"] = x["emb_solar"] / x["emb_solar_cap"]
    w = cfg["eu_wind_weight"]
    x["eu_lf"] = w * x["eu_wind_lf"] + (1 - w) * x["eu_solar_lf"]
    return x


def add_price_history(x, src, cfg):
    """Prices of auctions already run: same clock hour 1, 2 and 7 days back, D-1 mean, min and max, and the
    end of D-1, which is next to the first hours of the day being forecast."""
    for days in (1, 2, 7):
        x[f"price_lag_{days}d"] = take(x["price"], same_hour_days_ago(x.index, days), x.index)
    day_before = same_hour_days_ago(x.index, 1)
    x["pub_price"] = take(src["price"].set_index("valid_time")["publish_time"], day_before, x.index)
    x["ratio_lag_1d"] = x["price_lag_1d"] / take(x["clean_ref"], day_before, x.index)

    day_stats = x.groupby("delivery_date")["price"].agg(["mean", "min", "max"])
    previous_day = x["delivery_date"] - pd.Timedelta(days=1)
    for stat in ("mean", "min", "max"):
        x[f"price_d1_{stat}"] = previous_day.map(day_stats[stat])
    return add_end_of_day_before(x, src, cfg)


def add_end_of_day_before(x, src, cfg):
    """The last hours of D-1, all cleared the morning before the cut-off. The same hour yesterday is a full day
    away from the first hours of D; these are the hours just before them.

    last_ratio is the final hour's price over its fuel cost, last3_ratio the same for the final three hours,
    last_gap how far the final hour sits from the same hour yesterday, and evening_drop how much the price
    fell over the final three hours. They are filled for the first last_price_hours hours of D and empty
    after that, where they no longer say anything the other inputs do not.

    last_price (the final hour, GBP/MWh), last_cost (its clean_ref) and hours_in (hours since D started) are
    kept for the night trend in nightpath.py and the matched days in models/matched.py. They are not inputs
    of the tree models themselves.
    """
    start = pd.DatetimeIndex(x["delivery_date"]).tz_localize(AUCTION_TZ).tz_convert("UTC")
    price = {n: take(x["price"], start - pd.Timedelta(hours=n), x.index) for n in (1, 2, 3, 4)}
    cost = {n: take(x["clean_ref"], start - pd.Timedelta(hours=n), x.index) for n in (1, 2, 3)}
    published = src["price"].set_index("valid_time")["publish_time"]
    x["pub_last_price"] = take(published, start - pd.Timedelta(hours=1), x.index)
    x["last_price"] = price[1]
    x["last_cost"] = cost[1]
    x["hours_in"] = ((x.index - start) / pd.Timedelta(hours=1)).astype(int)

    early = x["hours_in"] < cfg["last_price_hours"]
    x["last_ratio"] = (price[1] / cost[1]).where(early)
    x["last3_ratio"] = ((price[1] + price[2] + price[3]) / (cost[1] + cost[2] + cost[3])).where(early)
    x["last_gap"] = x["last_ratio"] - x["ratio_lag_1d"]
    x["evening_drop"] = ((price[4] - price[1]) / cost[1]).where(early)
    return x


def add_recent_pricing(x, cfg):
    """What hours with similar residual demand cleared at over the last two weeks.

    The reference is the earlier delivery days within recent_days, cut to the same kind of day (working
    or not) when that leaves at least 48 hours. Each hour takes the recent_hours reference hours closest
    to it in residual demand. recent_ratio is the median of their price over their own day's clean_ref.
    recent_gap is in MW outside the reference range of residual demand: above zero is tighter than any
    reference hour, below zero looser, zero inside. All prices are from earlier days, so already published.
    """
    days_back, hours_taken = cfg["recent_days"], cfg["recent_hours"]
    ratio = (x["price"] / x["clean_ref"]).to_numpy()
    residual = x["residual_demand"].to_numpy()
    working = ((x["weekday"] < 5) & (x["is_holiday"] == 0)).to_numpy()
    rows_of = x.groupby("delivery_date").indices               # delivery day -> row numbers
    days = sorted(rows_of)
    recent_ratio = np.full(len(x), np.nan)
    recent_gap = np.full(len(x), np.nan)
    for i, day in enumerate(days):
        earlier = [d for d in days[max(0, i - days_back):i] if (day - d).days <= days_back]
        if len(earlier) < days_back // 2:
            continue                                            # too little history to say anything
        ref = np.concatenate([rows_of[d] for d in earlier])
        ref = ref[~np.isnan(ratio[ref]) & ~np.isnan(residual[ref])]
        today = rows_of[day]
        same_kind = ref[working[ref] == working[today[0]]]
        if len(same_kind) >= 48:
            ref = same_kind
        if len(ref) < hours_taken:
            continue
        loosest, tightest = residual[ref].min(), residual[ref].max()
        for row in today:
            if np.isnan(residual[row]):
                continue
            closest = ref[np.argsort(np.abs(residual[ref] - residual[row]), kind="stable")[:hours_taken]]
            recent_ratio[row] = np.median(ratio[closest])
            recent_gap[row] = max(residual[row] - tightest, 0.0) + min(residual[row] - loosest, 0.0)
    x["recent_ratio"] = recent_ratio
    x["recent_gap"] = recent_gap
    return x


def add_neighbour_prices(x, src, cfg):
    """Yesterday's day-ahead prices next door (tomorrow's are set after the GB gate), each over its own
    day's clean_ref. gb_premium is how far GB cleared above the neighbours, in the same units."""
    prices = src["eu_price"].set_index("valid_time")
    weights = pd.Series(cfg["country_weights"])
    weights = weights / weights.sum()
    neighbours = (prices[weights.index] * weights).sum(axis=1, min_count=len(weights)) * cfg["eur_gbp"]
    day_before = same_hour_days_ago(x.index, 1)
    fuel_cost_then = take(x["clean_ref"], day_before, x.index)
    x["eu_ratio_lag_1d"] = take(neighbours, day_before, x.index) / fuel_cost_then
    x["fr_ratio_lag_1d"] = take(prices["FR"] * cfg["eur_gbp"], day_before, x.index) / fuel_cost_then
    x["gb_premium_lag_1d"] = x["ratio_lag_1d"] - x["eu_ratio_lag_1d"]
    x["eu_ratio_d1_mean"] = x.groupby("delivery_date")["eu_ratio_lag_1d"].transform("mean")
    x["pub_eu_price"] = take(prices["publish_time"], day_before, x.index)

    # for neighbours.py: eu_ratio_lag_7d is an input; eu_ratio is its training target and not a model
    # input, since it is not set at the cut-off
    week_before = same_hour_days_ago(x.index, 7)
    x["eu_ratio_lag_7d"] = take(neighbours, week_before, x.index) / take(x["clean_ref"], week_before, x.index)
    x["eu_ratio"] = neighbours.reindex(x.index) / x["clean_ref"]
    return x


def cables_in_time(cfg):
    """Cables whose auction result is public by the cut-off, by the times in config.yaml."""
    return [cable for cable, clock in cfg["capacity_result_time"].items() if clock <= cfg["cutoff_local"]]


def capacity_inputs(cfg):
    """Capacity auction input names. A country gets its own spread when one of its cables publishes by the cut-off."""
    in_time = cables_in_time(cfg)
    countries = [c for c in dict.fromkeys(COUNTRY.values()) if c in {COUNTRY[cable] for cable in in_time}]
    return CAPACITY + [f"cap_{country}_spread" for country in countries]


def capacity_price(rows, eur_gbp):
    """Per hour, one direction: capacity price in GBP/MWh (MW-weighted, plain mean if none sold), MW sold."""
    hourly = rows.groupby("valid_time").agg(mw=("mw", "sum"), plain=("price", "mean"))
    paid = (rows["mw"] * rows["price"]).groupby(rows["valid_time"]).sum()
    weighted = paid / hourly["mw"].where(hourly["mw"] > 0)
    hourly["price"] = weighted.fillna(hourly["plain"]) * eur_gbp
    return hourly


def add_cable_capacity(x, src, cfg):
    """This morning's capacity auctions, for cables whose result is public at the cut-off.

    cap_imp and cap_exp are the capacity prices into and out of GB. cap_spread is imp minus exp, roughly how
    far the market expects GB to clear above the other end. cap_exp_share is the share of MW sold that points
    out of GB. Then a spread per country. cap_cables counts the cables behind each hour and is not an input
    (the live run uses it to flag a missing one).
    """
    results = src["capacity"]
    known = results[results["publish_time"] <= cutoff_for(results["valid_time"], cfg["cutoff_local"])]
    into_gb, out_of_gb = known["direction"] == "in", known["direction"] == "out"
    imp = capacity_price(known[into_gb], cfg["eur_gbp"]).reindex(x.index)
    exp = capacity_price(known[out_of_gb], cfg["eur_gbp"]).reindex(x.index)
    x["cap_imp"], x["cap_exp"] = imp["price"], exp["price"]
    x["cap_spread"] = x["cap_imp"] - x["cap_exp"]
    x["cap_exp_share"] = exp["mw"] / (exp["mw"] + imp["mw"])
    country = known["cable"].map(COUNTRY)
    for name in capacity_inputs(cfg)[len(CAPACITY):]:
        here = country == name.split("_")[1]
        x[name] = (capacity_price(known[here & into_gb], cfg["eur_gbp"])["price"].reindex(x.index)
                   - capacity_price(known[here & out_of_gb], cfg["eur_gbp"])["price"].reindex(x.index))
    x["cap_cables"] = known.groupby("valid_time")["cable"].nunique().reindex(x.index)
    x["pub_capacity"] = known.groupby("valid_time")["publish_time"].max().reindex(x.index)
    return x


def check_no_leakage(x):
    """Stop if any input was published after the cut-off of the delivery day it is used for."""
    for col in [c for c in x.columns if c.startswith("pub_")]:
        late = x[col].notna() & (x[col] > x["cutoff"])
        if late.any():
            hour = x.index[late][0]
            raise AssertionError(f"leak: {col} for {hour} was published {x.loc[hour, col]}, "
                                 f"after the cut-off {x.loc[hour, 'cutoff']}")


def build_features(src, cfg):
    """One row per delivery hour, indexed by valid_time (UTC): price, inputs, delivery_date, cutoff, pub_* columns."""
    cutoff_local = cfg["cutoff_local"]
    demand = latest_before_cutoff(src["demand"], ["demand"], cutoff_local)

    hours = pd.date_range(demand.index.min(), demand.index.max(), freq="h", name="valid_time")
    x = pd.DataFrame(index=hours)
    x["delivery_date"] = delivery_date(hours.to_series())
    x["cutoff"] = cutoff_for(hours.to_series(), cutoff_local)
    x["price"] = src["price"].set_index("valid_time")["price"].reindex(hours)

    x = add_calendar(x, src["holidays"])
    x = add_gb_balance(x, demand, src, cutoff_local)
    x = add_fuel(x, src)
    x = add_stack(x, src, cfg)
    x = add_weather(x, src, cfg)
    x = add_price_history(x, src, cfg)
    x = add_recent_pricing(x, cfg)
    x = add_neighbour_prices(x, src, cfg)
    if cfg.get("capacity_auctions"):
        x = add_cable_capacity(x, src, cfg)
    check_no_leakage(x)
    return x


def complete_days(x):
    """Rows of delivery days with every hour present and a price and core inputs for each."""
    core = ["price", "demand", "wind", "gas", "price_lag_1d"]
    hour_ok = x[core].notna().all(axis=1)
    good_hours = hour_ok.groupby(x["delivery_date"]).transform("sum")
    return x[good_hours == x["hours_in_day"]]
