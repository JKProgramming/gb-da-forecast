"""A transparent benchmark: one Lasso regression per hour of the day."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .base import NUMERIC, REGIMES, to_price, to_target


class LassoModel:
    """Lasso keeps few inputs and its coefficients can be read: the benchmark the boosted trees have to beat."""

    def __init__(self, cfg, mode=None):
        """mode is the target, as for the boosted trees."""
        self.mode = mode or cfg["target_mode"]
        self.by_hour = {}

    def inputs(self, x):
        """Numeric inputs plus the regime as three 0/1 columns. hour is left out: there is a model per hour."""
        d = x[[c for c in NUMERIC if c != "hour"]].copy()
        for regime in REGIMES:
            d["regime_" + regime] = (x["regime"] == regime).astype(float)
        return d

    def fit(self, train):
        """Fit one model for each hour of the day."""
        inputs = self.inputs(train)
        y = to_target(train["price"], train, self.mode)
        for hour in sorted(train["hour"].unique()):
            rows = train["hour"] == hour
            # fill gaps with the median, scale, then Lasso with its penalty picked on time-ordered folds.
            # An input that is empty for this hour (the end-of-yesterday prices after the first hours) stays in as zeros
            model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                                  LassoCV(cv=TimeSeriesSplit(4), n_alphas=30, max_iter=50000))
            self.by_hour[hour] = model.fit(inputs[rows], y[rows])
        return self

    def predict(self, x):
        """P50 from the model for each row's hour. There is no band."""
        inputs = self.inputs(x)
        pred = pd.Series(np.nan, index=x.index)
        for hour, model in self.by_hour.items():
            rows = x["hour"] == hour
            if rows.any():
                pred[rows] = model.predict(inputs[rows])
        p50 = to_price(pred.to_numpy(), x, self.mode)
        return pd.DataFrame({"p10": np.nan, "p50": p50, "p90": np.nan}, index=x.index)
