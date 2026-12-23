"""Shared by the models: the input list, the target scaling and the averaging and blending of forecasts."""
from ..anomaly import ANOMALY_FEATURES
from ..features import FEATURES
from ..neighbours import NEIGHBOUR_FEATURES
from ..nightpath import NIGHT_FEATURES

NUMERIC = FEATURES + ANOMALY_FEATURES + NIGHT_FEATURES + NEIGHBOUR_FEATURES
REGIMES = ["surplus", "gas", "scarcity"]
MAIN_TARGETS = ["ratio", "change"]      # the main forecast is the mean of the trees fitted to these two


def to_target(price, x, mode):
    """The training target. ratio: price over the clean cost of a reference CCGT, so a gas move rescales
    it and the trees need not extrapolate. change: that ratio minus yesterday's for the same hour.
    level: the price itself."""
    if mode == "level":
        return price
    ratio = price / x["clean_ref"]
    if mode == "change":
        return ratio - x["ratio_lag_1d"]
    return ratio


def to_price(pred, x, mode):
    """Undo to_target."""
    if mode == "level":
        return pred
    if mode == "change":
        pred = pred + x["ratio_lag_1d"].to_numpy()
    return pred * x["clean_ref"].to_numpy()


def average(forecasts):
    """The mean of several models' forecasts for the same hours, column by column."""
    shared = [c for c in forecasts[0].columns if all(c in f.columns for f in forecasts)]
    return sum(f[shared] for f in forecasts) / len(forecasts)


def blend(main, other, weight):
    """`main` with a share `weight` of `other` mixed into P50. P10 and P90 move by the same amount as P50,
    so the band keeps its width. Both are forecasts for the same hours."""
    return main.add(weight * (other["p50"] - main["p50"]), axis=0)


def night_mix(main, other, rows, cfg):
    """`blend` for the first night_mix_hours hours of each delivery day only; later hours are `main` as it is.
    `rows` are the feature rows of the same hours, for how far into its day each one is."""
    early = rows["hours_in"] < cfg["night_mix_hours"]
    return blend(main, other, cfg["night_mix_weight"] * early)
