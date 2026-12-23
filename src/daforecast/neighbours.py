"""Forecast of tomorrow's day-ahead price next door, an input to the GB models.

The continental auction closes 1h40 after the GB gate, so its price is unknown at the cut-off. A small
boosted-tree model forecasts it over fuel cost from the neighbours' weather, gas, the calendar and
their prices yesterday and a week ago. It is fitted on the training window only; training rows get
out-of-fold forecasts (five blocks of days, each forecast by a model fitted on the other four).
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

INPUTS = ["eu_wind_lf", "eu_solar_lf", "temp_eu", "eu_heating", "temp_fr", "anom_eu", "eu_cold_still",
          "gas", "hour", "weekday", "month",
          "eu_ratio_lag_1d", "fr_ratio_lag_1d", "eu_ratio_lag_7d", "eu_ratio_d1_mean"]
NEIGHBOUR_FEATURES = ["eu_fc_ratio", "eu_fc_change"]
BLOCKS = 5


def new_model(cfg):
    """Boosted trees for the median of the neighbours' price / clean_ref."""
    p = cfg["gbm"]
    return lgb.LGBMRegressor(
        objective="l1", n_estimators=cfg["neighbour_trees"],
        learning_rate=p["learning_rate"], num_leaves=p["num_leaves"],
        min_child_samples=p["min_child_samples"],
        subsample=p["subsample"], subsample_freq=1, colsample_bytree=p["colsample_bytree"],
        random_state=0, verbose=-1, n_jobs=4, deterministic=True, force_row_wise=True)


def neighbour_forecast(train, test, cfg):
    """train and test with eu_fc_ratio (forecast price / clean_ref) and eu_fc_change (minus yesterday's)."""
    y = train["eu_ratio"]
    known = y.notna()
    days = np.sort(train["delivery_date"].unique())
    block_of_day = pd.Series(np.arange(len(days)) * BLOCKS // len(days), index=days)
    block = train["delivery_date"].map(block_of_day)

    held_out = pd.Series(np.nan, index=train.index)
    for k in range(BLOCKS):
        inside = block == k
        model = new_model(cfg).fit(train.loc[~inside & known, INPUTS], y[~inside & known])
        held_out[inside] = model.predict(train.loc[inside, INPUTS])
    model = new_model(cfg).fit(train.loc[known, INPUTS], y[known])
    forecast = pd.Series(model.predict(test[INPUTS]), index=test.index)

    train = train.assign(eu_fc_ratio=held_out, eu_fc_change=held_out - train["eu_ratio_lag_1d"])
    test = test.assign(eu_fc_ratio=forecast, eu_fc_change=forecast - test["eu_ratio_lag_1d"])
    return train, test
