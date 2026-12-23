"""Nothing published after the cut-off (09:10 UK time, or 09:00 where a test says so) on the day before delivery
may reach the features."""
import pandas as pd
import pytest

from conftest import LATE, uk
from daforecast.features import FEATURES, add_recent_pricing, build_features, check_no_leakage, latest_before_cutoff
from daforecast.timeutil import cutoff_utc, delivery_hours


def one_period(runs):
    """A run table for the half hour 12:00 on 15 Jan 2025 (delivery day 15 Jan, cut-off 09:00 on the 14th)."""
    rows = [{"valid_time": pd.Timestamp("2025-01-15 12:00", tz="UTC"), "publish_time": published, "mw": mw}
            for published, mw in runs]
    return pd.DataFrame(rows)


def test_a_revision_after_the_cutoff_is_ignored():
    runs = one_period([(uk("2025-01-14", "08:45"), 30000.0), (uk("2025-01-14", "09:30"), LATE)])
    out = latest_before_cutoff(runs, ["mw"], "09:00")
    assert out["mw"].iloc[0] == 30000.0


def test_a_run_at_0905_is_used_and_one_at_0911_is_not():
    runs = one_period([(uk("2025-01-14", "08:45"), 1.0), (uk("2025-01-14", "09:05"), 2.0),
                       (uk("2025-01-14", "09:11"), LATE)])
    out = latest_before_cutoff(runs, ["mw"], "09:10")
    assert out["mw"].iloc[0] == 2.0
    assert latest_before_cutoff(runs, ["mw"], "09:00")["mw"].iloc[0] == 1.0


def test_the_latest_run_before_the_cutoff_wins():
    runs = one_period([(uk("2025-01-13", "08:45"), 1.0), (uk("2025-01-14", "07:15"), 2.0),
                       (uk("2025-01-14", "08:45"), 3.0)])
    out = latest_before_cutoff(runs, ["mw"], "09:00")
    assert out["mw"].iloc[0] == 3.0
    assert out["publish_time"].iloc[0] == uk("2025-01-14", "08:45")


def test_the_cutoff_follows_the_uk_clock():
    # 08:30 UTC is 08:30 in January (in time) but 09:30 in July (too late)
    winter = pd.DataFrame({"valid_time": [pd.Timestamp("2025-01-15 12:00", tz="UTC")],
                           "publish_time": [pd.Timestamp("2025-01-14 08:30", tz="UTC")], "mw": [1.0]})
    summer = pd.DataFrame({"valid_time": [pd.Timestamp("2025-07-15 12:00", tz="UTC")],
                           "publish_time": [pd.Timestamp("2025-07-14 08:30", tz="UTC")], "mw": [1.0]})
    assert len(latest_before_cutoff(winter, ["mw"], "09:00")) == 1
    assert len(latest_before_cutoff(summer, ["mw"], "09:00")) == 0


def test_no_late_run_reaches_the_features(autumn, spring):
    for src, x in (autumn, spring):
        # the made-up data stops, so its very last delivery day has no morning run after the late one
        inside = x[x["delivery_date"] < x["delivery_date"].max()]
        for col in ("demand", "wind", "emb_wind", "emb_solar"):
            assert inside[col].max() < LATE, col


def test_every_feed_is_audited(autumn):
    src, x = autumn
    audited = {c for c in x.columns if c.startswith("pub_")}
    assert audited == {"pub_demand", "pub_wind", "pub_embedded", "pub_fuel", "pub_generation",
                       "pub_weather", "pub_price", "pub_last_price", "pub_eu_price"}
    check_no_leakage(x)     # does not raise


def test_the_audit_catches_a_late_input(autumn):
    src, x = autumn
    bad = x.copy()
    hour = bad.index[400]
    bad.loc[hour, "pub_wind"] = bad.loc[hour, "cutoff"] + pd.Timedelta(minutes=1)
    with pytest.raises(AssertionError, match="pub_wind"):
        check_no_leakage(bad)


def scramble_after(src, moment):
    """Copy of the sources with every number published after `moment` replaced by nonsense."""
    out = {}
    for name, frame in src.items():
        frame = frame.copy()
        if "publish_time" in frame:
            late = frame["publish_time"] > moment
            numbers = [c for c in frame.select_dtypes("number").columns if c != "point"]
            frame.loc[late, numbers] = frame.loc[late, numbers] * 3 + 1000
        out[name] = frame
    return out


# the strongest check: wreck everything that was not yet public, and the day's features must not move.
# The days are an ordinary one, both clock-change days and the day after each.
@pytest.mark.parametrize("season, day", [
    ("autumn", "2025-10-20"), ("autumn", "2025-10-26"), ("autumn", "2025-10-27"),
    ("spring", "2025-03-24"), ("spring", "2025-03-30"), ("spring", "2025-03-31"),
])
def test_features_do_not_change_when_the_future_does(season, day, cfg, request):
    src, x = request.getfixturevalue(season)
    wrecked = build_features(scramble_after(src, cutoff_utc(day, cfg["cutoff_local"])), cfg)
    columns = FEATURES + ["regime", "gb_lf", "eu_lf", "gb_solar_lf"]
    hours = delivery_hours(day)
    pd.testing.assert_frame_equal(x.loc[hours, columns], wrecked.loc[hours, columns])
    assert x.loc[hours, "price"].ne(wrecked.loc[hours, "price"]).all()     # the scramble did reach that day's prices


@pytest.mark.parametrize("season, day", [("autumn", "2025-10-21"), ("autumn", "2025-10-26"), ("autumn", "2025-10-27"),
                                         ("spring", "2025-03-30"), ("spring", "2025-03-31")])
def test_the_end_of_the_day_before_is_the_hour_before_the_day_starts(season, day, cfg, request):
    src, x = request.getfixturevalue(season)
    hours = delivery_hours(day)
    early, rest = hours[:cfg["last_price_hours"]], hours[cfg["last_price_hours"]:]
    last = hours[0] - pd.Timedelta(hours=1)
    assert x.loc[last, "delivery_date"] == pd.Timestamp(day) - pd.Timedelta(days=1)
    assert x.loc[early, "last_ratio"].to_numpy() == pytest.approx(x.loc[last, "price"] / x.loc[last, "clean_ref"])
    three_hours = [last - pd.Timedelta(hours=n) for n in (0, 1, 2)]
    expected = x.loc[three_hours, "price"].sum() / x.loc[three_hours, "clean_ref"].sum()
    assert x.loc[early, "last3_ratio"].to_numpy() == pytest.approx(expected)
    fall = x.loc[last - pd.Timedelta(hours=3), "price"] - x.loc[last, "price"]
    assert x.loc[early, "evening_drop"].to_numpy() == pytest.approx(fall / x.loc[last, "clean_ref"])
    gap = x.loc[early, "last_ratio"] - x.loc[early, "ratio_lag_1d"]
    assert x.loc[early, "last_gap"].to_numpy() == pytest.approx(gap.to_numpy())
    # only the first hours of the day get them
    assert x.loc[rest, ["last_ratio", "last3_ratio", "last_gap", "evening_drop"]].isna().all().all()
    # that auction cleared the morning before the cut-off
    assert (x.loc[hours, "pub_last_price"] < x.loc[hours, "cutoff"]).all()


def test_the_neighbours_prices_are_yesterdays(cfg, autumn):
    src, x = autumn
    day = pd.Timestamp("2025-10-21")
    hours = delivery_hours(day)
    # the continental auction for a day is published at 13:00 the day before, four hours after our cut-off
    assert (src["eu_price"].set_index("valid_time").loc[hours, "publish_time"] > x.loc[hours, "cutoff"]).all()
    france = src["eu_price"].set_index("valid_time")["FR"]
    yesterday = delivery_hours(day - pd.Timedelta(days=1))
    expected = france.loc[yesterday].to_numpy() * cfg["eur_gbp"] / x.loc[yesterday, "clean_ref"].to_numpy()
    assert x.loc[hours, "fr_ratio_lag_1d"].to_numpy() == pytest.approx(expected)


def fortnight(cfg, last_day_price=None):
    """Sixteen made-up working days of 24 hours in which the price over fuel cost is exactly residual
    demand / 20,000. Residual demand runs from 10,000 to 21,500 MW through each day."""
    days = pd.bdate_range("2025-01-06", periods=16)
    x = pd.DataFrame({"delivery_date": days.repeat(24), "hour": list(range(24)) * 16})
    x["weekday"], x["is_holiday"] = x["delivery_date"].dt.weekday, 0
    x["residual_demand"] = 10000.0 + 500.0 * x["hour"]
    x["clean_ref"] = 80.0
    x["price"] = x["residual_demand"] / 20000 * x["clean_ref"]
    if last_day_price is not None:
        x.loc[x["delivery_date"] == days[-1], "price"] = last_day_price
    return add_recent_pricing(x, cfg), days


def test_recent_pricing_reads_the_price_of_similar_hours(cfg):
    x, days = fortnight(cfg)
    last = x[x["delivery_date"] == days[-1]]
    # every hour finds earlier hours with exactly its own residual demand, so it gets exactly their ratio
    assert last["recent_ratio"].to_numpy() == pytest.approx(last["residual_demand"].to_numpy() / 20000)
    assert (last["recent_gap"] == 0).all()
    assert x[x["delivery_date"] == days[0]]["recent_ratio"].isna().all()        # no history yet


def test_recent_pricing_never_reads_the_day_itself(cfg):
    plain, days = fortnight(cfg)
    changed, _ = fortnight(cfg, last_day_price=9999.0)
    last = plain["delivery_date"] == days[-1]
    assert plain.loc[last, "recent_ratio"].equals(changed.loc[last, "recent_ratio"])


def test_recent_gap_measures_how_far_outside_the_fortnight_an_hour_is(cfg):
    x, days = fortnight(cfg)
    x.loc[x.index[-1], "residual_demand"] = 25000.0        # the last hour: 3,500 MW tighter than anything before
    x.loc[x.index[-2], "residual_demand"] = 9000.0         # the hour before it: 1,000 MW looser
    out = add_recent_pricing(x, cfg)
    assert out["recent_gap"].iloc[-1] == 3500.0
    assert out["recent_gap"].iloc[-2] == -1000.0
