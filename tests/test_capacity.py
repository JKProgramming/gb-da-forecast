"""The optional capacity auction inputs: the ENTSO-E answer is read whole, the key stays private, and
only the cables whose result is public at the cut-off reach the features."""
import numpy as np
import pandas as pd
import pytest
import requests

from daforecast.backtest import fitted_inputs
from daforecast.data import entsoe
from daforecast.data.sources import load_capacity
from daforecast.features import build_features, capacity_inputs, check_no_leakage, complete_days
from daforecast.models import GBMQuantileModel
from daforecast.predict import cables_missing, stale_feeds
from daforecast.timeutil import cutoff_utc, delivery_hours
from test_no_leakage import scramble_after

EARLY = ["BritNed", "Nemo", "Viking"]       # results out before 09:00; the three French cables come later
NINE = "09:00"                              # the cut-off most of these tests use; the default in config.yaml is 09:10


def answer(start, end, points):
    """An ENTSO-E answer with one period. `points` are (position, MW, price)."""
    body = "".join(f"<Point><position>{position}</position><quantity>{mw}</quantity>"
                   f"<price.amount>{price}</price.amount></Point>" for position, mw, price in points)
    return ('<Publication_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-3:publicationdocument:7:3">'
            f"<TimeSeries><curveType>A03</curveType><Period><timeInterval><start>{start}</start><end>{end}</end>"
            f"</timeInterval><resolution>PT60M</resolution>{body}</Period></TimeSeries></Publication_MarketDocument>")


def switched_on(src, cfg, seed=5):
    """The made-up sources with auction results added for all six cables, the settings with the switch
    on, and the features built from the two."""
    rng = np.random.default_rng(seed)
    hours = src["price"]["valid_time"]
    results = [pd.DataFrame({"valid_time": hours, "cable": cable, "direction": direction,
                             "mw": rng.uniform(50, 1000, len(hours)).round(), "price": rng.uniform(0, 40, len(hours))})
               for cable in entsoe.CABLES for direction in ("in", "out")]
    results = entsoe.add_result_time(pd.concat(results, ignore_index=True), cfg["capacity_result_time"])
    src, cfg = dict(src, capacity=results), dict(cfg, capacity_auctions=True)
    return src, cfg, build_features(src, cfg)


@pytest.fixture(scope="module")
def autumn_on(cfg, autumn):
    """The autumn weeks with capacity auctions switched on and a 09:00 cut-off."""
    return switched_on(autumn[0], dict(cfg, cutoff_local=NINE))


@pytest.fixture(scope="module")
def spring_on(cfg, spring):
    """The spring weeks with capacity auctions switched on and a 09:00 cut-off."""
    return switched_on(spring[0], dict(cfg, cutoff_local=NINE))


def price_paid(results, hour, direction, cables, cfg):
    """What cap_imp or cap_exp should be for one hour: the MW-weighted price over `cables`, in GBP."""
    wanted = (results["valid_time"] == hour) & (results["direction"] == direction) & results["cable"].isin(cables)
    rows = results[wanted]
    return (rows["mw"] * rows["price"]).sum() / rows["mw"].sum() * cfg["eur_gbp"]


def test_a_missing_point_repeats_the_one_before():
    # ENTSO-E leaves a point out when it equals the one before: positions 2 and 4 are not sent here
    rows = entsoe.parse(answer("2025-01-14T23:00Z", "2025-01-15T03:00Z", [(1, 500, 12.5), (3, 200, 0.4)]), "Nemo", "in")
    assert [(mw, price) for _, _, _, mw, price in rows] == [(500.0, 12.5), (500.0, 12.5), (200.0, 0.4), (200.0, 0.4)]
    assert rows[0][0] == pd.Timestamp("2025-01-14 23:00", tz="UTC")
    assert rows[-1][0] == pd.Timestamp("2025-01-15 02:00", tz="UTC")


def test_the_25_hour_day_is_read_whole():
    rows = entsoe.parse(answer("2025-10-25T22:00Z", "2025-10-26T23:00Z", [(1, 1000, 3.0)]), "IFA", "out")
    assert len(rows) == 25
    assert {(mw, price) for _, _, _, mw, price in rows} == {(1000.0, 3.0)}


def test_the_key_comes_from_the_environment_or_the_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("ENTSOE_TOKEN", raising=False)
    assert entsoe.read_token(tmp_path) is None
    (tmp_path / ".env").write_text("OTHER=1\nENTSOE_TOKEN='from-the-file'\n")
    assert entsoe.read_token(tmp_path) == "from-the-file"
    monkeypatch.setenv("ENTSOE_TOKEN", "from-the-environment")
    assert entsoe.read_token(tmp_path) == "from-the-environment"


def test_a_failed_request_never_quotes_the_key(monkeypatch):
    def fail(url, params, **_):
        """What the HTTP library does when the site is down: an error that quotes the full address."""
        raise requests.ConnectionError(f"could not reach {url}?securityToken={params['securityToken']}")
    monkeypatch.setattr(entsoe.requests, "get", fail)
    monkeypatch.setattr(entsoe.time, "sleep", lambda seconds: None)
    with pytest.raises(RuntimeError) as problem:
        entsoe.ask({"in_Domain": "a", "out_Domain": "b"}, "SECRET-KEY")
    assert "SECRET-KEY" not in str(problem.value)
    assert problem.value.__context__ is None        # the library's own error is not chained on behind it


def test_switched_on_without_a_key_says_what_to_do(cfg, tmp_path, monkeypatch):
    monkeypatch.delenv("ENTSOE_TOKEN", raising=False)
    on = dict(cfg, capacity_auctions=True, root=str(tmp_path))
    with pytest.raises(RuntimeError, match="ENTSOE_TOKEN"):
        load_capacity(on, pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-10"), tmp_path, False)


def test_when_entsoe_is_down_the_cache_is_used(cfg, tmp_path, monkeypatch, capsys):
    def down(start, end, token):
        """ENTSO-E not answering."""
        raise RuntimeError("ENTSO-E capacity auctions: request failed (ConnectTimeout)")
    monkeypatch.setenv("ENTSOE_TOKEN", "any-key")
    monkeypatch.setattr(entsoe, "fetch_capacity", down)
    saved = pd.DataFrame({"valid_time": [pd.Timestamp("2025-01-05 12:00", tz="UTC")], "cable": ["Nemo"],
                          "direction": ["in"], "mw": [900.0], "price": [4.0]})
    saved.to_parquet(tmp_path / "capacity_auctions.parquet", index=False)
    on = dict(cfg, capacity_auctions=True, root=str(tmp_path))
    out = load_capacity(on, pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-10"), tmp_path, False)
    assert out["mw"].tolist() == [900.0]
    assert out["publish_time"].iloc[0] == pd.Timestamp("2025-01-04 08:45", tz="UTC")     # Nemo's result time
    assert "WARNING" in capsys.readouterr().out


def test_at_a_0900_cutoff_only_the_early_cables_count(cfg, autumn_on):
    src, on, x = autumn_on
    hour = delivery_hours("2025-10-21")[12]
    assert x.loc[hour, "cap_imp"] == pytest.approx(price_paid(src["capacity"], hour, "in", EARLY, cfg))
    assert x.loc[hour, "cap_exp"] == pytest.approx(price_paid(src["capacity"], hour, "out", EARLY, cfg))
    assert x.loc[hour, "cap_spread"] == pytest.approx(x.loc[hour, "cap_imp"] - x.loc[hour, "cap_exp"])
    assert capacity_inputs(on)[-3:] == ["cap_nl_spread", "cap_be_spread", "cap_dk_spread"]
    assert "cap_fr_spread" not in x
    assert x.loc[hour, "pub_capacity"] == cutoff_utc("2025-10-21", "08:55")              # Viking, the last of the three


def test_at_the_default_cutoff_all_six_cables_count(cfg, autumn):
    src, on, x = switched_on(autumn[0], cfg)
    hour = delivery_hours("2025-10-21")[12]
    assert on["cutoff_local"] == "09:10"
    assert x.loc[hour, "cap_cables"] == 6
    assert x.loc[hour, "cap_imp"] == pytest.approx(price_paid(src["capacity"], hour, "in", list(entsoe.CABLES), cfg))
    assert "cap_fr_spread" in x
    assert x.loc[hour, "pub_capacity"] == cutoff_utc("2025-10-21", "09:10")             # IFA and IFA2, exactly at it


def test_a_later_cutoff_brings_the_french_cables_in(cfg, autumn_on):
    src, on, x = autumn_on
    later = build_features(src, dict(on, cutoff_local="09:10"))
    hour = delivery_hours("2025-10-21")[12]
    all_six = price_paid(src["capacity"], hour, "in", list(entsoe.CABLES), cfg)
    assert later.loc[hour, "cap_imp"] == pytest.approx(all_six)
    french = price_paid(src["capacity"], hour, "in", ["IFA", "IFA2", "ElecLink"], cfg) \
        - price_paid(src["capacity"], hour, "out", ["IFA", "IFA2", "ElecLink"], cfg)
    assert later.loc[hour, "cap_fr_spread"] == pytest.approx(french)
    assert later.loc[hour, "cap_imp"] != pytest.approx(x.loc[hour, "cap_imp"])


# the same strong check as for the other feeds: wreck everything not yet public, and the day's capacity
# inputs must not move. An ordinary day, both clock-change days and the day after each.
@pytest.mark.parametrize("season, day", [
    ("autumn_on", "2025-10-20"), ("autumn_on", "2025-10-26"), ("autumn_on", "2025-10-27"),
    ("spring_on", "2025-03-24"), ("spring_on", "2025-03-30"), ("spring_on", "2025-03-31"),
])
def test_capacity_inputs_do_not_change_when_the_future_does(season, day, request):
    src, on, x = request.getfixturevalue(season)
    wrecked = build_features(scramble_after(src, cutoff_utc(day, on["cutoff_local"])), on)
    hours, columns = delivery_hours(day), capacity_inputs(on)
    assert x.loc[hours, columns].notna().all().all()
    pd.testing.assert_frame_equal(x.loc[hours, columns], wrecked.loc[hours, columns])
    # the scramble did reach that day's French results, which come out after the cut-off
    french = src["capacity"][src["capacity"]["valid_time"].isin(hours) & (src["capacity"]["cable"] == "IFA")]
    assert (french["publish_time"] > cutoff_utc(day, on["cutoff_local"])).all()


def test_capacity_is_audited_like_every_other_feed(autumn_on):
    src, on, x = autumn_on
    assert "pub_capacity" in x
    check_no_leakage(x)     # does not raise
    bad = x.copy()
    hour = bad.index[400]
    bad.loc[hour, "pub_capacity"] = bad.loc[hour, "cutoff"] + pd.Timedelta(minutes=1)
    with pytest.raises(AssertionError, match="pub_capacity"):
        check_no_leakage(bad)


def test_the_trees_see_capacity_prices_only_when_switched_on(cfg, autumn_on):
    src, on, x = autumn_on
    data = complete_days(x)
    early = data["delivery_date"] < "2025-11-03"
    train, test = fitted_inputs(data[early], data[~early], on)
    quick = dict(on, gbm=dict(on["gbm"], early_stopping_days=7, max_rounds=60))
    model = GBMQuantileModel(quick, "ratio").fit(train)
    assert set(capacity_inputs(on)) <= set(model.importance().index)
    assert len(model.predict(test)) == len(test)
    assert not set(capacity_inputs(on)) & set(GBMQuantileModel(cfg, "ratio").inputs(train).columns)


def test_the_live_feed_check_covers_capacity_only_when_it_is_there(autumn, autumn_on):
    day = "2025-10-21"
    hours, cutoff = delivery_hours(day), cutoff_utc(day, NINE)
    name = "capacity auction results"
    assert name not in stale_feeds(autumn[1].loc[hours], cutoff)        # switched off: no column, no warning
    rows = autumn_on[2].loc[hours].copy()
    assert name not in stale_feeds(rows, cutoff)
    rows["pub_capacity"] = pd.NaT                                        # this morning's results never arrived
    assert name in stale_feeds(rows, cutoff)


def test_a_cable_with_no_result_for_the_day_is_counted(cfg, autumn, autumn_on):
    src, on, x = autumn_on
    hours = delivery_hours("2025-10-21")
    assert cables_missing(x.loc[hours], on) == 0
    assert cables_missing(autumn[1].loc[hours], cfg) == 0               # switched off: nothing is expected
    results = src["capacity"]
    not_yet = (results["cable"] == "Viking") & results["valid_time"].isin(hours)
    late = build_features(dict(src, capacity=results[~not_yet]), on)
    assert cables_missing(late.loc[hours], on) == 1
    assert cables_missing(late.loc[delivery_hours("2025-10-20")], on) == 0
