"""A second match by eye: past days whose wind and solar shares of demand ran like this day's, hour by hour,
and whose evening before ended at a similar price.

The profile of the matched days is then rolled on from the last price of the day before, which is already
known, so the day starts next to where yesterday ended.

I first matched on a planned-inertia curve as well (gas, nuclear and must-run plant expected to run, each
times a constant). It made no difference to the forecast this model feeds, so it is left out.
"""
import numpy as np
import pandas as pd

CURVES = ["wind_share", "solar_share"]
HOURS = 23                              # every delivery day has at least 23 hours, so days are compared on these


def hourly_curves(x):
    """The two curves days are matched on, one row per hour: forecast wind and forecast solar as shares of
    forecast demand."""
    return pd.DataFrame({"wind_share": (x["wind"] + x["emb_wind"]) / x["demand"],
                         "solar_share": x["emb_solar"] / x["demand"], "hours_in": x["hours_in"],
                         "delivery_date": x["delivery_date"]})


def by_day(hourly, name):
    """One row per delivery day and one column per hour into the day, for one hourly column."""
    return hourly.pivot(index="delivery_date", columns="hours_in", values=name)


def level_and_shape(curve):
    """A day's curve split into its mean and what is left after taking the mean off."""
    level = curve.mean(axis=1)
    return level, curve.sub(level, axis=0)


class MatchedDaysModel:
    """The K past days closest in the level and the shape of each curve and in the last price of the day
    before, all three counting about the same. The forecast is the median of what those days cleared at over
    their own fuel cost, hour by hour, moved by the gap between this day's last price and theirs. The move
    is full at the first hour and fades with fade_hours.

    There is no band, as for similar days.
    """

    def __init__(self, cfg):
        """K and the fade come from config.yaml."""
        self.k = cfg["matched_days"]["neighbours"]
        self.fade_hours = cfg["matched_days"]["fade_hours"]

    def fit(self, train):
        """Keep each training day's curves, its last price over fuel cost and its price over fuel cost by
        hour, and the spread of each thing days are matched on."""
        hourly = hourly_curves(train)
        early = hourly[hourly["hours_in"] < HOURS]
        self.curves = {name: by_day(early, name).dropna() for name in CURVES}
        self.spread = {}
        for name, curve in self.curves.items():
            level, shape = level_and_shape(curve)
            self.spread[name] = (level.std(), np.sqrt((shape ** 2).mean(axis=1)).mean())
        first_hour = train[train["hours_in"] == 0].set_index("delivery_date")
        self.last = (first_hour["last_price"] / first_hour["last_cost"]).dropna()
        self.ratio = by_day(hourly.assign(ratio=train["price"] / train["clean_ref"]), "ratio")
        days = self.last.index.intersection(self.ratio[self.ratio[range(HOURS)].notna().all(axis=1)].index)
        for curve in self.curves.values():
            days = days.intersection(curve.index)
        self.days = days
        return self

    def nearest(self, curves, last):
        """The K training days closest to one day, given its curves (a dict of rows) and its last price
        over fuel cost."""
        total = (self.last[self.days] - last).abs() / self.last.std()
        for name in CURVES:
            past_level, past_shape = level_and_shape(self.curves[name].loc[self.days])
            level, shape = curves[name].mean(), curves[name] - curves[name].mean()
            level_spread, shape_spread = self.spread[name]
            total = total + (past_level - level).abs() / level_spread
            total = total + np.sqrt(((past_shape - shape) ** 2).mean(axis=1)) / shape_spread
        return total.nsmallest(self.k).index

    def nearest_days(self, day_rows):
        """The matched days of the one delivery day in `day_rows`, nearest first."""
        hourly = hourly_curves(day_rows)
        early = hourly[hourly["hours_in"] < HOURS]
        today = {name: by_day(early, name).iloc[0].fillna(self.curves[name].median()) for name in CURVES}
        first = day_rows.iloc[0]
        return self.nearest(today, first["last_price"] / first["last_cost"])

    def predict(self, x):
        """P50 for every hour in x: the matched days' median price over fuel cost for that hour of the day,
        rolled on from this day's last price, times this hour's fuel cost."""
        hourly = hourly_curves(x)
        early = hourly[hourly["hours_in"] < HOURS]
        curves = {name: by_day(early, name).reindex(columns=range(HOURS)) for name in CURVES}
        first_hour = x[x["hours_in"] == 0].set_index("delivery_date")
        last = (first_hour["last_price"] / first_hour["last_cost"]).fillna(self.last.median())
        p50 = pd.Series(np.nan, index=x.index)
        for day in last.index:
            # a missing input is put at the middle of the training days, as the similar-days model does
            today = {name: curves[name].loc[day].fillna(self.curves[name].median()) for name in CURVES}
            near = self.nearest(today, last[day])
            profile = self.ratio.loc[near].median().reindex(range(25)).ffill()    # a 25th hour takes the one before
            step = last[day] - self.last[near].median()
            rows = x["delivery_date"] == day
            hours_in = x.loc[rows, "hours_in"]
            ratio = hours_in.map(profile) + step * np.exp(-(hours_in + 1) / self.fade_hours)
            p50[rows] = ratio * x.loc[rows, "clean_ref"]
        return pd.DataFrame({"p10": np.nan, "p50": p50, "p90": np.nan}, index=x.index)
