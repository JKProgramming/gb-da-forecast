"""Where on the gas stack the price is set. Gas sets the price only when a CCGT is marginal, so its
cost enters through a stack position:

    CCGT needed   = residual demand - nuclear - must-run plant - net imports     (not below zero)
    utilisation   = CCGT needed / CCGT available
    efficiency    = straight line from the best CCGT (utilisation 0) to the worst (utilisation 1)
    marginal cost = (gas + carbon x emission factor) / efficiency + variable cost

The efficiency line and regime thresholds are assumptions in config.yaml.
"""
import numpy as np
import pandas as pd


def fuel_cost(gas, carbon, cfg):
    """Cost of burning gas in GBP per MWh thermal: the gas plus the carbon on its emissions."""
    return gas + carbon * cfg["emission_factor"]


def clean_ref(gas, carbon, cfg):
    """Clean cost of a reference CCGT (ref_efficiency), GBP/MWh electric; the ratio target is divided by it."""
    return fuel_cost(gas, carbon, cfg) / cfg["ref_efficiency"] + cfg["vom"]


def efficiency_at(utilisation, cfg):
    """CCGT efficiency at a stack position, straight from best (0) to worst (1)."""
    u = np.clip(utilisation, 0.0, 1.0)
    return cfg["efficiency_best"] + (cfg["efficiency_worst"] - cfg["efficiency_best"]) * u


def stack_features(x, cfg):
    """Stack columns for a frame with residual_demand, nuclear_lag, mustrun_lag, net_imports_lag, ccgt_avail,
    gas and carbon."""
    s = pd.DataFrame(index=x.index)
    s["clean_ref"] = clean_ref(x["gas"], x["carbon"], cfg)

    needed = x["residual_demand"] - x["nuclear_lag"] - x["mustrun_lag"] - x["net_imports_lag"]
    s["ccgt_required"] = needed.clip(lower=0.0)
    s["ccgt_utilisation"] = s["ccgt_required"] / x["ccgt_avail"]
    efficiency = efficiency_at(s["ccgt_utilisation"], cfg)
    s["marginal_srmc"] = fuel_cost(x["gas"], x["carbon"], cfg) / efficiency + cfg["vom"]

    s["regime"] = "gas"         # also the label when utilisation is unknown
    s.loc[s["ccgt_utilisation"] < cfg["surplus_below"], "regime"] = "surplus"
    s.loc[s["ccgt_utilisation"] > cfg["scarcity_above"], "regime"] = "scarcity"
    return s


def regime_table(x):
    """Hours, mean price, mean price / clean_ref and negative-price hours per regime."""
    priced = x.dropna(subset=["price", "clean_ref"])
    regime = priced["regime"]
    ratio = priced["price"] / priced["clean_ref"]
    table = pd.DataFrame({"hours": regime.value_counts(),
                          "mean_price": priced["price"].groupby(regime).mean(),
                          "price_over_clean_ref": ratio.groupby(regime).mean(),
                          "negative_hours": (priced["price"] < 0).groupby(regime).sum()})
    return table.reindex(["surplus", "gas", "scarcity"]).round(2)
