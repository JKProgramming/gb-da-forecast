"""The stack: marginal cost rises with utilisation and with gas, and the regimes sit where config says."""
import numpy as np
import pandas as pd

from daforecast.models.base import to_price, to_target
from daforecast.stack import clean_ref, efficiency_at, stack_features


def frame(residual_demand, gas=30.0, ccgt_avail=20000.0):
    """Rows with the given residual demand and 8 GW of nuclear, must-run and imports ahead of the CCGTs."""
    x = pd.DataFrame({"residual_demand": np.atleast_1d(residual_demand).astype(float)})
    x["nuclear_lag"], x["mustrun_lag"], x["net_imports_lag"] = 4000.0, 2000.0, 2000.0
    x["ccgt_avail"], x["gas"], x["carbon"] = ccgt_avail, gas, 68.0
    return x


def test_clean_ref_by_hand(cfg):
    # (30 + 68 x 0.184) / 0.50 + 2 = 87.024
    assert abs(clean_ref(30.0, 68.0, cfg) - 87.024) < 1e-9


def test_efficiency_runs_from_best_to_worst(cfg):
    assert efficiency_at(0.0, cfg) == cfg["efficiency_best"]
    assert efficiency_at(1.0, cfg) == cfg["efficiency_worst"]
    assert efficiency_at(1.7, cfg) == cfg["efficiency_worst"]       # held at the ends
    assert efficiency_at(-0.3, cfg) == cfg["efficiency_best"]


def test_cost_rises_with_utilisation(cfg):
    s = stack_features(frame([9000, 13000, 18000, 23000, 27000]), cfg)
    assert s["ccgt_utilisation"].is_monotonic_increasing
    assert s["marginal_srmc"].is_monotonic_increasing
    assert s["marginal_srmc"].iloc[-1] > s["marginal_srmc"].iloc[0]


def test_cost_rises_with_gas(cfg):
    cheap = stack_features(frame(18000, gas=20.0), cfg)["marginal_srmc"].iloc[0]
    dear = stack_features(frame(18000, gas=40.0), cfg)["marginal_srmc"].iloc[0]
    assert dear > cheap


def test_cost_at_mid_stack_by_hand(cfg):
    # 18,000 MW residual - 8,000 MW ahead of gas = 10,000 MW of CCGT, half of the 20,000 MW available.
    # efficiency = 0.57 - 0.12 x 0.5 = 0.51; cost = (30 + 68 x 0.184) / 0.51 + 2 = 85.357
    s = stack_features(frame(18000), cfg)
    assert s["ccgt_required"].iloc[0] == 10000
    assert s["ccgt_utilisation"].iloc[0] == 0.5
    assert abs(s["marginal_srmc"].iloc[0] - 85.357) < 0.001


def test_regimes(cfg):
    #                           no gas needed | mid stack | nearly everything on
    s = stack_features(frame([6000, 18000, 27500]), cfg)
    assert list(s["regime"]) == ["surplus", "gas", "scarcity"]
    assert s["ccgt_required"].iloc[0] == 0      # never negative


def test_unknown_utilisation_is_labelled_gas(cfg):
    s = stack_features(frame(18000, ccgt_avail=np.nan), cfg)
    assert s["regime"].iloc[0] == "gas"


def test_ratio_target_round_trip(cfg):
    x = stack_features(frame([12000, 18000]), cfg)
    price = pd.Series([70.0, 110.0])
    ratio = to_target(price, x, "ratio")
    assert np.allclose(ratio, price / x["clean_ref"])
    assert np.allclose(to_price(ratio.to_numpy(), x, "ratio"), price)
    assert to_target(price, x, "level") is price
