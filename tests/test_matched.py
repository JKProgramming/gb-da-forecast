"""The matched days come from the training window, start next to the last price of the day before, and
reach the main forecast in the first hours of the day only."""
import numpy as np
import pandas as pd
import pytest

from daforecast.backtest import fitted_inputs
from daforecast.features import complete_days
from daforecast.models import MatchedDaysModel, night_mix


@pytest.fixture(scope="module")
def parts(cfg, autumn):
    """Made-up features cut into a training part and a test week that holds the 25-hour day."""
    data = complete_days(autumn[1])
    train, test = data[data["delivery_date"] < "2025-10-24"], data[data["delivery_date"] >= "2025-10-24"]
    return fitted_inputs(train, test.head(24 * 6 + 1), cfg)


def test_matched_days_give_a_price_for_every_hour(cfg, parts):
    train, test = parts
    pred = MatchedDaysModel(cfg).fit(train).predict(test)
    assert pred.index.equals(test.index)
    assert pred["p50"].notna().all()
    assert (test.groupby("delivery_date").size() == 25).any()      # the 25-hour day is in there


def test_matched_days_never_see_the_prices_they_forecast(cfg, parts):
    train, test = parts
    model = MatchedDaysModel(cfg).fit(train)
    changed = test.assign(price=test["price"] + 500.0)
    assert model.predict(test)["p50"].equals(model.predict(changed)["p50"])
    assert model.days.max() < test["delivery_date"].min()


def test_the_step_from_the_last_price_is_full_at_the_start_and_fades(cfg, parts):
    train, test = parts
    day = test[test["delivery_date"] == test["delivery_date"].iloc[0]]
    model = MatchedDaysModel(cfg).fit(train)
    lower = day.assign(last_price=day["last_price"] - 30.0)         # the evening before ends GBP 30 lower
    move = (model.predict(lower)["p50"] - model.predict(day)["p50"]).to_numpy()
    same_days = set(model.nearest_days(day)) == set(model.nearest_days(lower))
    if same_days:                                                   # then the whole move is the step
        fade = np.exp(-(np.arange(len(day)) + 1) / cfg["matched_days"]["fade_hours"])
        expected = -30.0 / day["last_cost"].iloc[0] * fade * day["clean_ref"].to_numpy()
        assert np.allclose(move, expected)
    assert move[0] < -15.0
    assert abs(move[-1]) < abs(move[0])


def test_the_night_mix_only_moves_the_first_hours(cfg, parts):
    _, test = parts
    main = pd.DataFrame({"p10": 90.0, "p50": 100.0, "p90": 110.0}, index=test.index)
    other = pd.DataFrame({"p10": np.nan, "p50": 60.0, "p90": np.nan}, index=test.index)
    mixed = night_mix(main, other, test, cfg)
    early = (test["hours_in"] < cfg["night_mix_hours"]).to_numpy()
    assert np.allclose(mixed.loc[early, "p50"], 100.0 - 40.0 * cfg["night_mix_weight"])
    assert np.allclose(mixed.loc[early, "p90"] - mixed.loc[early, "p10"], 20.0)        # the band keeps its width
    assert mixed[~early].equals(main[~early])
    assert early.sum() == cfg["night_mix_hours"] * test["delivery_date"].nunique()
