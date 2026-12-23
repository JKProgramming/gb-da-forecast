"""The night trend is the usual move from the last price of the day before, by wind band and hour, and it
is fitted on the training rows only."""
import numpy as np
import pandas as pd

from daforecast.backtest import fitted_inputs
from daforecast.features import complete_days
from daforecast.nightpath import MIN_NIGHTS, fit_night_path, night_features, night_rows


def nights(moves, wind_share, days=30):
    """Made-up rows: `days` delivery days of four night hours each, the price `moves[k]` above the last
    price of the day before in hour k, and the same wind share throughout."""
    index = pd.date_range("2025-01-01", periods=days * 4, freq="h", tz="UTC", name="valid_time")
    x = pd.DataFrame({"hours_in": np.tile(np.arange(4), days), "last_price": 80.0, "demand": 30000.0,
                      "wind": 30000.0 * wind_share, "emb_wind": 0.0, "clean_ref": 100.0, "is_clock_change": 0},
                     index=index)
    x["price"] = x["last_price"] + np.tile(moves, days)
    return x


def test_the_path_is_the_median_move_of_its_wind_band(cfg):
    calm, windy = nights([-1.0, -2.0, -3.0, -4.0], 0.2), nights([-10.0, -20.0, -30.0, -40.0], 0.95)
    path = fit_night_path(pd.concat([calm, windy.set_index(windy.index + pd.Timedelta(days=60))]), cfg)
    assert path.loc[(0, 2)] == -3.0
    assert path.loc[(3, 2)] == -30.0


def test_a_band_seen_on_too_few_nights_takes_the_move_of_all_bands(cfg):
    calm, windy = nights([-1.0, -2.0, -3.0, -4.0], 0.2), nights([-50.0] * 4, 0.95, days=MIN_NIGHTS - 15)
    path = fit_night_path(pd.concat([calm, windy.set_index(windy.index + pd.Timedelta(days=60))]), cfg)
    assert path.loc[(3, 1)] == -2.0                 # five windy nights are not enough: the median of all 35
    assert path.loc[(1, 1)] == -2.0                 # a band never seen gets the same


def test_the_anchor_is_last_price_plus_the_move_over_fuel_cost(cfg):
    windy = nights([-10.0, -20.0, -30.0, -40.0], 0.95)
    out = night_features(windy, fit_night_path(windy, cfg), cfg)
    assert np.allclose(out["night_anchor"].iloc[:4], [0.70, 0.60, 0.50, 0.40])


def test_the_night_trend_never_sees_the_days_it_is_used_on(cfg, autumn):
    data = complete_days(autumn[1])
    early = data["delivery_date"] < "2025-11-03"
    train, test = data[early], data[~early]
    changed = test.assign(price=test["price"] + 500.0)          # the prices being forecast must not matter
    first, second = fitted_inputs(train, test, cfg)[1], fitted_inputs(train, changed, cfg)[1]
    assert first["night_anchor"].equals(second["night_anchor"])

    covered = night_rows(test, cfg).index
    assert first.loc[covered, "night_anchor"].notna().all()
    assert first["night_anchor"].drop(covered).isna().all()
    assert (first.loc[covered, "hours_in"] < cfg["night_path_hours"]).all()
