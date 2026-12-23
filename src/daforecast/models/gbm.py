"""The main model: gradient-boosted trees with a quantile loss, one model per quantile."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from ..features import capacity_inputs
from .base import NUMERIC, REGIMES, to_price, to_target

# fixed thread count and histogram method, so a rerun on another machine gives the same trees
SAME_EVERY_RUN = {"n_jobs": 4, "deterministic": True, "force_row_wise": True}


def band_widening(actual, low, high, share):
    """How far both ends of a band have to move out for `share` of `actual` to fall inside it.
    Negative means the band was too wide and should come in."""
    outside_by = np.maximum(low - actual, actual - high)      # below zero when the price is inside the band
    return np.quantile(outside_by, share)


class GBMQuantileModel:
    """LightGBM fitted once per quantile, pooled over hours (hour is an input), not 24 separate models.

    The newest days of the training window are held back twice over. Early stopping on them sets the
    number of trees, then the model is refitted on the whole window. They also set the band: quantile
    trees are too confident on unseen days, so P10 and P90 both move out by the one amount that puts
    the right share of the held-back prices inside.
    """

    def __init__(self, cfg, mode=None):
        """mode is the target: "ratio", "change" or "level". The default is target_mode in config.yaml."""
        self.cfg = cfg
        self.mode = mode or cfg["target_mode"]
        self.quantiles = cfg["quantiles"]
        # the capacity auction prices are inputs only when the switch in config.yaml is on
        self.extra = capacity_inputs(cfg) if cfg.get("capacity_auctions") else []
        self.models = {}
        self.widen = 0.0

    def inputs(self, x):
        """The numeric inputs plus the regime as a category."""
        d = x[NUMERIC + self.extra].copy()
        d["regime"] = pd.Categorical(x["regime"], categories=REGIMES)
        return d

    def new_model(self, q, trees):
        """An unfitted LightGBM for quantile q with a given number of trees."""
        p = self.cfg["gbm"]
        return lgb.LGBMRegressor(
            objective="quantile", alpha=q, n_estimators=trees,
            learning_rate=p["learning_rate"], num_leaves=p["num_leaves"],
            min_child_samples=p["min_child_samples"],
            subsample=p["subsample"], subsample_freq=1, colsample_bytree=p["colsample_bytree"],
            random_state=0, verbose=-1, **SAME_EVERY_RUN)

    def fit(self, train):
        """Fit one model per quantile, then work out how far the band has to be widened."""
        p = self.cfg["gbm"]
        inputs = self.inputs(train)
        y = to_target(train["price"], train, self.mode)
        # hold back the newest days to find out how many trees are enough
        held_from = train["delivery_date"].max() - pd.Timedelta(days=p["early_stopping_days"])
        recent = train["delivery_date"] > held_from
        held_back = {}
        for q in self.quantiles:
            trial = self.new_model(q, p["max_rounds"])
            trial.fit(inputs[~recent], y[~recent], eval_X=inputs[recent], eval_y=y[recent],
                      callbacks=[lgb.early_stopping(p["early_stopping_rounds"], verbose=False)])
            trees = max(50, trial.best_iteration_)
            held_back[q] = trial.predict(inputs[recent], num_iteration=trees)
            self.models[q] = self.new_model(q, trees).fit(inputs, y)
        lowest, highest = self.quantiles[0], self.quantiles[-1]
        self.widen = band_widening(y[recent], held_back[lowest], held_back[highest], highest - lowest)
        return self

    def predict(self, x):
        """p10, p50, p90 in GBP/MWh, and p10_raw and p90_raw: the band before it was widened."""
        inputs = self.inputs(x)
        raw = np.column_stack([self.models[q].predict(inputs) for q in self.quantiles])
        raw = np.sort(raw, axis=1)                          # stops the 10th percentile crossing above the 50th
        middle = raw[:, len(self.quantiles) // 2]
        cols = {"p10": np.minimum(raw[:, 0] - self.widen, middle), "p50": middle,
                "p90": np.maximum(raw[:, -1] + self.widen, middle),
                "p10_raw": raw[:, 0], "p90_raw": raw[:, -1]}
        prices = {name: to_price(values, x, self.mode) for name, values in cols.items()}
        return pd.DataFrame(prices, index=x.index)

    def importance(self):
        """Share of the total gain that each input accounts for, in the median model."""
        booster = self.models[self.quantiles[len(self.quantiles) // 2]].booster_
        gain = pd.Series(booster.feature_importance(importance_type="gain"), index=booster.feature_name())
        return (gain / gain.sum()).sort_values(ascending=False)
