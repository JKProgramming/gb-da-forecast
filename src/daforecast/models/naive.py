"""The baseline every model has to beat: copy a recent day."""
import numpy as np
import pandas as pd


class NaiveModel:
    """Same hour yesterday. Saturday, Sunday and Monday copy the same day a week earlier instead,
    because yesterday is the wrong kind of day for those three."""

    def fit(self, train):
        """Nothing to learn; here so every model has the same interface."""
        return self

    def predict(self, x):
        """P50 copied from the price a day or a week earlier. There is no band."""
        week_ago_days = x["weekday"].isin([5, 6, 0])        # Sat, Sun, Mon
        p50 = x["price_lag_7d"].where(week_ago_days, x["price_lag_1d"])
        p50 = p50.fillna(x["price_lag_1d"])
        return pd.DataFrame({"p10": np.nan, "p50": p50, "p90": np.nan}, index=x.index)
