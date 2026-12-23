"""The cross-check a trader does by eye: find the past days that looked most like this one and see
what they cleared at."""
import numpy as np
import pandas as pd

BY_BLOCK = ["gas_need", "renewables"]


def day_table(x):
    """One row per delivery day with what days are matched on: gas need and renewable output in each
    four-hour block, the day's gas cost, and whether it is a working day (1) or not (0)."""
    hourly = pd.DataFrame({"gas_need": x["ccgt_required"],
                           "renewables": x["wind"] + x["emb_wind"] + x["emb_solar"]})
    block = ((x["hour"] + 1) % 24) // 4             # 23:00 to 03:00 UK is block 0: the six EFA blocks
    t = hourly.groupby([x["delivery_date"], block]).mean().unstack()
    t.columns = [f"{name}_{b}" for name, b in t.columns]
    by_day = x.groupby("delivery_date")
    t["gas_cost"] = by_day["clean_ref"].mean()
    working = (by_day["weekday"].first() < 5) & (by_day["is_holiday"].first() == 0)
    t["working_day"] = working.astype(float)
    return t


class SimilarDaysModel:
    """The K past days of the same kind (working day or not) closest in gas need, renewable output
    and gas cost. Each cleared at some multiple of its own stack cost, hour by hour; the forecast is the
    median multiple for that clock hour times this day's stack cost, so the similar days give the premium
    and the stack the level.

    Gaps are in standard deviations of the training window, so the three inputs count the same.
    There is no band: a handful of days is too few for honest percentiles.
    """

    def __init__(self, cfg):
        """K, the number of days to match, comes from config.yaml."""
        self.k = cfg["similar_days"]["neighbours"]

    def fit(self, train):
        """Keep the day table of the training window, the spread of each input, and each hour's
        price over its own stack cost."""
        self.days = day_table(train).dropna()
        renewables = train["wind"] + train["emb_wind"] + train["emb_solar"]
        self.spread = {"gas_need": train["ccgt_required"].std(), "renewables": renewables.std(),
                       "gas_cost": self.days["gas_cost"].std()}
        self.hours = pd.DataFrame({"premium": train["price"] / train["marginal_srmc"], "price": train["price"],
                                   "day": train["delivery_date"], "hour": train["hour"]})
        return self

    def nearest(self, day_row):
        """The K past days closest to one row of a day table: their distances, nearest first."""
        past = self.days[self.days["working_day"] == day_row["working_day"]]
        total = ((past["gas_cost"] - day_row["gas_cost"]) / self.spread["gas_cost"]) ** 2
        for name in BY_BLOCK:
            blocks = [c for c in past.columns if c.startswith(name + "_")]
            gap = (past[blocks] - day_row[blocks]) / self.spread[name]
            total = total + (gap ** 2).mean(axis=1)             # mean over the blocks, so each input counts once
        return np.sqrt(total).nsmallest(self.k)

    def predict(self, x):
        """P50 for every hour in x: the matched days' median premium times this day's stack cost."""
        days = day_table(x).fillna(self.days.median())          # a missing input is put at the middle
        # an hour with a hole in the generation data has no stack cost: it takes the hours' either side
        stack_cost = x["marginal_srmc"].interpolate(limit_direction="both")
        p50 = pd.Series(np.nan, index=x.index)
        for day, day_row in days.iterrows():
            near = self.nearest(day_row).index
            by_hour = self.hours[self.hours["day"].isin(near)].groupby("hour")["premium"].median()
            rows = x["delivery_date"] == day
            p50[rows] = x.loc[rows, "hour"].map(by_hour) * stack_cost[rows]
        return pd.DataFrame({"p10": np.nan, "p50": p50, "p90": np.nan}, index=x.index)

    def matches(self, x):
        """The past days matched to the one delivery day in x, nearest first: how far away each is, the
        daily means of what it was matched on, and the mean price it cleared at."""
        day_row = day_table(x).fillna(self.days.median()).iloc[0]
        near = self.nearest(day_row)
        past = self.days.loc[near.index]
        out = pd.DataFrame({"distance": near})
        for name in BY_BLOCK:
            out[name] = past[[c for c in past.columns if c.startswith(name + "_")]].mean(axis=1)
        out["gas_cost"] = past["gas_cost"]
        out["mean_price"] = self.hours.groupby("day")["price"].mean().reindex(near.index)
        return out.round({"distance": 2, "gas_need": 0, "renewables": 0, "gas_cost": 1, "mean_price": 1})
