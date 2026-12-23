"""Clock rules. All timestamps are UTC. The delivery day is a CET calendar day (23:00 to 23:00 UK time,
23 or 25 hours on clock-change days); the forecast for day D is made at the cut-off UK time on D-1.
"""
import numpy as np
import pandas as pd

AUCTION_TZ = "Europe/Paris"
UK_TZ = "Europe/London"


def delivery_date(valid_time):
    """Delivery day of each UTC hour in a Series, as a date with no time zone."""
    return valid_time.dt.tz_convert(AUCTION_TZ).dt.tz_localize(None).dt.normalize()


def delivery_hours(day):
    """The UTC hours of one delivery day: 24 of them, or 23 / 25 on a clock-change day."""
    day = pd.Timestamp(day).normalize()
    start = day.tz_localize(AUCTION_TZ).tz_convert("UTC")
    end = (day + pd.Timedelta(days=1)).tz_localize(AUCTION_TZ).tz_convert("UTC")
    return pd.date_range(start, end, freq="h", inclusive="left")


def cutoff_utc(day, cutoff_local):
    """When the forecast for delivery day `day` is made: cutoff_local ("09:10") UK time on the day before."""
    local = pd.Timestamp(day).normalize() - pd.Timedelta(days=1) + pd.Timedelta(cutoff_local + ":00")
    return local.tz_localize(UK_TZ).tz_convert("UTC")


def cutoff_for(valid_time, cutoff_local):
    """cutoff_utc for a Series of UTC hours."""
    local = delivery_date(valid_time) - pd.Timedelta(days=1) + pd.Timedelta(cutoff_local + ":00")
    return local.dt.tz_localize(UK_TZ).dt.tz_convert("UTC")


def same_hour_days_ago(hours, days):
    """For each UTC hour, the UTC hour with the same CET clock time `days` days earlier.

    Not 24 x days hours back: that is an hour out across a clock change, and on the 25-hour day it lands
    inside the same delivery day, on a price not yet published.
    """
    clock = hours.tz_convert(AUCTION_TZ).tz_localize(None) - pd.Timedelta(days=days)
    # 02:00 is missing on the March change day (use 03:00) and happens twice in October (use the first)
    first = np.ones(len(clock), dtype=bool)
    return clock.tz_localize(AUCTION_TZ, nonexistent="shift_forward", ambiguous=first).tz_convert("UTC")
