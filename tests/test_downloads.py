"""When a download fails: the cache falls back to its file, a first download stops the run, and the forecast
names a feed that does not cover the whole day."""
import json

import pandas as pd
import pytest
import requests

from daforecast.data import cache
from daforecast.data.cache import cached
from daforecast.predict import stale_feeds
from daforecast.timeutil import cutoff_utc, delivery_hours

KEY = ["valid_time"]


def two_days(start, end):
    """Hourly rows for 1 and 2 January 2025, whatever dates are asked for."""
    return pd.DataFrame({"valid_time": pd.date_range("2025-01-01", periods=48, freq="h", tz="UTC"), "value": 1.0})


def refused(start, end):
    """A source that is limiting requests."""
    raise RuntimeError("HTTP 429 from https://example.org/api")


def test_a_refresh_that_fails_uses_the_file_and_says_so(tmp_path, capsys):
    first = cached("feed", two_days, "2025-01-01", "2025-01-02", tmp_path, KEY)
    note = (tmp_path / "feed.json").read_text()
    again = cached("feed", refused, "2025-01-01", "2025-01-02", tmp_path, KEY, refresh=True)
    assert again.equals(first)
    assert "WARNING: feed was not refreshed (HTTP 429 from https://example.org/api); using feed.parquet" in \
        capsys.readouterr().out
    assert (tmp_path / "feed.json").read_text() == note          # so the next run asks for the same days again


def test_an_answer_with_no_data_in_it_counts_as_a_failed_refresh(tmp_path, capsys):
    def error_body(start, end):
        """A source that answers 200 with an error message where the data should be."""
        return {"reason": "too many requests"}["hourly"]
    first = cached("feed", two_days, "2025-01-01", "2025-01-02", tmp_path, KEY)
    assert cached("feed", error_body, "2025-01-01", "2025-01-02", tmp_path, KEY, refresh=True).equals(first)
    assert "WARNING: feed was not refreshed" in capsys.readouterr().out


def test_a_file_that_stops_short_is_still_used_when_the_source_is_down(tmp_path, capsys):
    cached("feed", two_days, "2025-01-01", "2025-01-02", tmp_path, KEY)
    later = cached("feed", refused, "2025-01-01", "2025-01-05", tmp_path, KEY)
    assert len(later) == 48
    assert json.loads((tmp_path / "feed.json").read_text())["end"] == "2025-01-02"
    assert "WARNING" in capsys.readouterr().out


def test_a_first_download_that_fails_stops_the_run(tmp_path):
    with pytest.raises(RuntimeError, match="HTTP 429"):
        cached("feed", refused, "2025-01-01", "2025-01-02", tmp_path, KEY)
    assert not (tmp_path / "feed.parquet").exists()


def test_a_dead_connection_is_reported_by_address_and_kind(monkeypatch):
    def dead(url, **kwargs):
        """No network."""
        raise requests.ConnectionError("a long message from the HTTP library")
    monkeypatch.setattr(cache.requests, "get", dead)
    monkeypatch.setattr(cache.time, "sleep", lambda seconds: None)
    with pytest.raises(RuntimeError, match=r"no answer from https://example.org/api \(ConnectionError\)"):
        cache.get("https://example.org/api")


def test_a_feed_that_stops_part_way_through_the_day_is_named(cfg, autumn):
    day = "2025-10-21"
    hours, cutoff = delivery_hours(day), cutoff_utc(day, cfg["cutoff_local"])
    rows = autumn[1].loc[hours].copy()
    assert "weather forecast" not in stale_feeds(rows, cutoff)
    rows.loc[hours[12:], "pub_weather"] = pd.NaT                # the file was last filled a day ago
    assert "weather forecast" in stale_feeds(rows, cutoff)
