"""The delivery day is a CET day: 23 hours on the March change, 25 in October, 23:00 to 23:00 UK time."""
import pandas as pd
import pytest

from daforecast.features import complete_days
from daforecast.timeutil import cutoff_utc, delivery_date, delivery_hours, same_hour_days_ago

SHORT_DAY, LONG_DAY, NORMAL_DAY = "2025-03-30", "2025-10-26", "2025-06-15"


def test_delivery_day_lengths():
    assert len(delivery_hours(SHORT_DAY)) == 23
    assert len(delivery_hours(LONG_DAY)) == 25
    assert len(delivery_hours(NORMAL_DAY)) == 24


@pytest.mark.parametrize("day", [SHORT_DAY, LONG_DAY, NORMAL_DAY, "2025-01-15"])
def test_delivery_day_starts_at_23_uk_the_evening_before(day):
    first = delivery_hours(day)[0].tz_convert("Europe/London")
    assert first.hour == 23
    assert first.date() == (pd.Timestamp(day) - pd.Timedelta(days=1)).date()


@pytest.mark.parametrize("day", [SHORT_DAY, LONG_DAY, NORMAL_DAY])
def test_every_hour_maps_back_to_its_day(day):
    hours = delivery_hours(day).to_series()
    assert (delivery_date(hours) == pd.Timestamp(day)).all()


def test_the_default_cutoff_is_ten_past_nine(cfg):
    assert cfg["cutoff_local"] == "09:10"
    assert cutoff_utc("2025-07-10", cfg["cutoff_local"]) == pd.Timestamp("2025-07-09 08:10", tz="UTC")


def test_cutoff_is_nine_uk_time_the_day_before():
    assert cutoff_utc("2025-07-10", "09:00") == pd.Timestamp("2025-07-09 08:00", tz="UTC")     # summer time
    assert cutoff_utc("2025-01-10", "09:00") == pd.Timestamp("2025-01-09 09:00", tz="UTC")


@pytest.mark.parametrize("day", ["2025-03-29", SHORT_DAY, "2025-03-31", "2025-10-25", LONG_DAY, "2025-10-27"])
def test_a_one_day_look_back_lands_in_the_previous_delivery_day(day):
    hours = delivery_hours(day)
    back = same_hour_days_ago(hours, 1).to_series()
    assert (delivery_date(back) == pd.Timestamp(day) - pd.Timedelta(days=1)).all()


def test_a_plain_24_hour_shift_would_leak_on_the_long_day():
    # why same_hour_days_ago exists: 24 hours before the last hour of the 25-hour day is the same day
    last_hour = delivery_hours(LONG_DAY)[-1:]
    shifted = (last_hour - pd.Timedelta(hours=24)).to_series()
    assert (delivery_date(shifted) == pd.Timestamp(LONG_DAY)).all()


def test_features_on_the_clock_change_days(autumn, spring):
    for (src, x), day, n_hours in ((autumn, LONG_DAY, 25), (spring, SHORT_DAY, 23)):
        rows = x[x["delivery_date"] == pd.Timestamp(day)]
        assert len(rows) == n_hours
        assert (rows["is_clock_change"] == 1).all()
        assert rows[["price_lag_1d", "price_lag_2d", "price_lag_7d", "ratio_lag_1d"]].notna().all().all()
        assert rows[["last_ratio", "last3_ratio", "last_gap", "evening_drop"]].iloc[:6].notna().all().all()
        day_after = x[x["delivery_date"] == pd.Timestamp(day) + pd.Timedelta(days=1)]
        assert len(day_after) == 24 and (day_after["is_clock_change"] == 0).all()
        assert day_after["price_lag_1d"].notna().all()
        assert pd.Timestamp(day) in set(complete_days(x)["delivery_date"])

