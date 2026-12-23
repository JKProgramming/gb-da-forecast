"""The night trend: where the first hours of a delivery day usually sit against the last hour of the day before.

That last hour cleared in yesterday's auction, so its price is known at the cut-off. On a windy night the price
keeps falling from it, by more the windier it is. The usual move is a small table by wind share and hour,
fitted on the training window only.
"""
import numpy as np
import pandas as pd

NIGHT_FEATURES = ["night_anchor"]
WIND_SHARE_EDGES = [0.4, 0.7, 0.9]      # forecast wind over forecast demand, cut into four bands
MIN_NIGHTS = 20                         # a band and hour seen on fewer nights takes the move of all bands


def night_rows(x, cfg):
    """The hours the night trend covers, the first night_path_hours of each delivery day, with the wind band
    of each and how many hours into the day it is."""
    wind_share = (x["wind"] + x["emb_wind"]) / x["demand"]
    rows = pd.DataFrame({"band": np.searchsorted(WIND_SHARE_EDGES, wind_share, side="right"),
                         "hours_in": x["hours_in"]}, index=x.index)
    return rows[(x["hours_in"] < cfg["night_path_hours"]) & wind_share.notna() & x["last_price"].notna()]


def fit_night_path(train, cfg):
    """The median move in GBP/MWh from the last hour of the day before to each night hour, by wind band,
    from the training rows. Clock-change days are left out."""
    rows = night_rows(train[train["is_clock_change"] == 0], cfg)
    rows["move"] = train["price"] - train["last_price"]
    all_bands = rows.groupby("hours_in")["move"].median()
    grid = pd.MultiIndex.from_product([range(len(WIND_SHARE_EDGES) + 1), all_bands.index], names=["band", "hours_in"])
    cell = rows.groupby(["band", "hours_in"])["move"].agg(["median", "count"]).reindex(grid)
    every_band = all_bands.reindex(grid.get_level_values("hours_in")).to_numpy()
    return cell["median"].where(cell["count"] >= MIN_NIGHTS, every_band)


def night_features(x, path, cfg):
    """x with night_anchor added: the last price of the day before plus the usual move for this hour's wind
    band, over the hour's fuel cost. Empty after the first night_path_hours hours of the day."""
    rows = night_rows(x, cfg)
    move = pd.Series(path.reindex(pd.MultiIndex.from_frame(rows[["band", "hours_in"]])).to_numpy(), index=rows.index)
    return x.assign(night_anchor=(x["last_price"] + move.reindex(x.index)) / x["clean_ref"])
