"""A second kind of tree: Extra-Trees, one pooled model. Optional, see extra_trees_weight in config.yaml."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from ..features import capacity_inputs
from .base import NUMERIC, REGIMES, to_price, to_target


class ExtraTreesModel:
    """Extra-Trees fitted to one target across all hours. Its random splits make different mistakes from
    the boosted trees', so a small share of it can lower the error."""

    def __init__(self, cfg, mode=None):
        """mode is the target: "ratio" (the default, the one tested), "change" or "level"."""
        self.cfg = cfg
        self.mode = mode or "ratio"
        # the same extra inputs as the boosted trees, so the two kinds of tree always see the same columns
        self.extra = capacity_inputs(cfg) if cfg.get("capacity_auctions") else []
        self.model = None
        self.medians = None

    def inputs(self, x):
        """The numeric inputs plus the regime as a whole number. Blanks get the training median, then 0."""
        d = x[NUMERIC + self.extra].copy()
        d["regime"] = pd.Categorical(x["regime"], categories=REGIMES).codes
        return d if self.medians is None else d.fillna(self.medians).fillna(0.0)

    def fit(self, train):
        """Fit the forest on the same rows as the boosted trees."""
        p = self.cfg["extra_trees"]
        self.medians = self.inputs(train).median()
        y = to_target(train["price"], train, self.mode)
        # fixed seed and thread count, so a rerun gives the same forest
        self.model = ExtraTreesRegressor(n_estimators=p["trees"], min_samples_leaf=p["min_samples_leaf"],
                                         max_features=p["max_features"], n_jobs=4, random_state=0)
        self.model.fit(self.inputs(train), y)
        return self

    def predict(self, x):
        """P50 in GBP/MWh. There is no band."""
        p50 = to_price(self.model.predict(self.inputs(x)), x, self.mode)
        return pd.DataFrame({"p10": np.nan, "p50": p50, "p90": np.nan}, index=x.index)
