"""The models give the same kind of answer, the boosted trees' band is honest and in order, the
similar-days model matches the days it should, and the forecast of the neighbours' price is made
without the prices it is forecasting."""
import numpy as np
import pandas as pd
import pytest

from daforecast.backtest import fitted_inputs, run_backtest
from daforecast.config import first_test_day
from daforecast.features import complete_days
from daforecast.models import (ExtraTreesModel, GBMQuantileModel, LassoModel, NaiveModel, SimilarDaysModel, average,
                               blend)
from daforecast.models.base import to_price, to_target
from daforecast.models.gbm import band_widening
from daforecast.models.similar import day_table
from daforecast.neighbours import BLOCKS, neighbour_forecast


@pytest.fixture(scope="module")
def parts(cfg, autumn):
    """Made-up features cut into a training part and a test week, fitted inputs included."""
    data = complete_days(autumn[1])
    train, test = data[data["delivery_date"] < "2025-11-03"], data[data["delivery_date"] >= "2025-11-03"]
    return fitted_inputs(train, test, cfg)


def test_band_widening_puts_the_right_share_inside():
    actual = np.arange(100.0)
    low, high = np.full(100, 30.0), np.full(100, 60.0)      # far too narrow: only 31% inside
    widen = band_widening(actual, low, high, 0.8)
    inside = (actual >= low - widen) & (actual <= high + widen)
    assert abs(inside.mean() - 0.8) < 0.011


def test_band_widening_pulls_in_a_band_that_is_too_wide():
    actual = np.arange(100.0)
    assert band_widening(actual, np.full(100, -50.0), np.full(100, 150.0), 0.8) < 0


def test_every_model_returns_one_row_per_hour(cfg, parts):
    train, test = parts
    quick = dict(cfg, gbm=dict(cfg["gbm"], early_stopping_days=7, max_rounds=60))
    small_forest = dict(cfg, extra_trees=dict(cfg["extra_trees"], trees=30))
    models = [NaiveModel(), SimilarDaysModel(cfg), LassoModel(cfg), ExtraTreesModel(small_forest)]
    models += [GBMQuantileModel(quick, target_mode) for target_mode in ("ratio", "change", "level")]
    for model in models:
        pred = model.fit(train).predict(test)
        assert list(pred.index) == list(test.index)
        assert pred["p50"].notna().all()


def test_band_stays_in_order(cfg, parts):
    train, test = parts
    quick = dict(cfg, gbm=dict(cfg["gbm"], early_stopping_days=7, max_rounds=60))
    views = [GBMQuantileModel(quick, target_mode).fit(train).predict(test) for target_mode in ("ratio", "change")]
    for pred in views + [average(views)]:
        assert (pred["p10"] <= pred["p50"]).all() and (pred["p50"] <= pred["p90"]).all()


@pytest.mark.parametrize("target_mode", ["ratio", "change", "level"])
def test_target_scaling_undoes_itself(target_mode, parts):
    train, _ = parts
    y = to_target(train["price"], train, target_mode)
    assert to_price(y.to_numpy(), train, target_mode) == pytest.approx(train["price"].to_numpy())


def test_average_is_the_mean_of_the_shared_columns():
    a = pd.DataFrame({"p10": [1.0], "p50": [2.0], "p90": [3.0], "extra": [9.0]})
    b = pd.DataFrame({"p10": [3.0], "p50": [4.0], "p90": [7.0]})
    assert average([a, b]).iloc[0].to_dict() == {"p10": 2.0, "p50": 3.0, "p90": 5.0}


def test_neighbour_forecast_never_sees_the_price_it_forecasts(cfg, parts):
    train, test = parts
    assert train["eu_fc_ratio"].notna().all() and test["eu_fc_ratio"].notna().all()

    # wreck the neighbours' prices in the first block of days. A training row's forecast comes from a
    # model fitted on the other blocks, so the forecasts for those days must not move
    days = np.sort(train["delivery_date"].unique())
    first_block = train["delivery_date"].isin(days[:len(days) // BLOCKS])
    wrecked = train.drop(columns=["eu_fc_ratio", "eu_fc_change"])
    wrecked.loc[first_block, "eu_ratio"] = 50.0
    again, _ = neighbour_forecast(wrecked, test.drop(columns=["eu_fc_ratio", "eu_fc_change"]), cfg)
    before, after = train.loc[first_block, "eu_fc_ratio"], again.loc[first_block, "eu_fc_ratio"]
    assert after.to_numpy() == pytest.approx(before.to_numpy())
    assert not np.allclose(again.loc[~first_block, "eu_fc_ratio"], train.loc[~first_block, "eu_fc_ratio"])


def test_similar_days_are_the_same_kind_of_day(cfg, parts):
    train, test = parts
    few = dict(cfg, similar_days={"neighbours": 5})             # the made-up history has only four weekends
    model = SimilarDaysModel(few).fit(train)
    for day, day_row in day_table(test).iterrows():
        near = model.nearest(day_row)
        assert len(near) == 5
        assert (near.index < day).all()                         # only days from the training window
        assert (model.days.loc[near.index, "working_day"] == day_row["working_day"]).all()
        assert near.is_monotonic_increasing                     # nearest first


def test_similar_days_copes_with_a_hole_in_the_stack_inputs(cfg, parts):
    train, test = parts
    holed = test.copy()
    holed.loc[holed.index[5], "marginal_srmc"] = np.nan
    pred = SimilarDaysModel(dict(cfg, similar_days={"neighbours": 5})).fit(train).predict(holed)
    assert pred["p50"].notna().all()


def test_a_day_is_its_own_nearest_match(cfg, parts):
    train, _ = parts
    model = SimilarDaysModel(cfg).fit(train)
    day = model.days.index[10]
    near = model.nearest(model.days.loc[day])
    assert near.index[0] == day and near.iloc[0] == 0


def band(p10, p50, p90):
    """A one-row forecast with a band, as the boosted trees return."""
    return pd.DataFrame({"p10": [p10], "p50": [p50], "p90": [p90]})


def test_blend_moves_p50_by_the_weight_times_the_gap_and_keeps_the_band():
    main, other = band(60.0, 80.0, 120.0), band(np.nan, 100.0, np.nan)
    out = blend(main, other, 0.25)
    assert out["p50"][0] == pytest.approx(85.0)             # 0.75 * 80 + 0.25 * 100
    assert out["p90"][0] - out["p10"][0] == pytest.approx(60.0)
    assert out["p10"][0] <= out["p50"][0] <= out["p90"][0]
    assert out["p10"][0] == pytest.approx(65.0) and out["p90"][0] == pytest.approx(125.0)


def test_blend_with_weight_zero_is_the_main_forecast():
    main, other = band(60.0, 80.0, 120.0), band(np.nan, 100.0, np.nan)
    pd.testing.assert_frame_equal(blend(main, other, 0.0), main)


def test_the_second_kind_of_tree_is_off_in_config_yaml(cfg):
    assert cfg["extra_trees_weight"] == 0


def test_the_test_window_starts_on_test_start_or_test_months_back(cfg):
    assert first_test_day(dict(cfg, test_start="2025-03-23"), "2026-12-22") == pd.Timestamp("2025-03-23")
    assert first_test_day(dict(cfg, test_start="", test_months=9), "2026-12-22") == pd.Timestamp("2026-03-22")


def test_the_main_forecast_is_the_blend_when_the_weight_is_on(cfg, autumn):
    quick = dict(cfg, test_start="", test_months=0, gbm=dict(cfg["gbm"], early_stopping_days=7, max_rounds=60),
                 extra_trees=dict(cfg["extra_trees"], trees=30))
    models = {"gbm_ratio": lambda: GBMQuantileModel(quick, "ratio"),
              "gbm_change": lambda: GBMQuantileModel(quick, "change"),
              "extra_trees": lambda: ExtraTreesModel(quick)}
    result = run_backtest(autumn[1], quick, models, {"gbm_boosted": ["gbm_ratio", "gbm_change"]},
                          {"gbm": ("gbm_boosted", "extra_trees", 0.25)})
    p50 = result.pivot_table(index=["delivery_date", "hour"], columns="model", values="p50")
    assert len(p50) > 0
    np.testing.assert_allclose(p50["gbm"], 0.75 * p50["gbm_boosted"] + 0.25 * p50["extra_trees"])
