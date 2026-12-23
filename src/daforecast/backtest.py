"""Walk-forward backtest: train on a rolling window, forecast the next block of days, move on.

The three fitted inputs, the renewable anomaly, the night trend and the neighbours' price forecast, are
refitted on each training window, so every forecast uses only days before its own.
"""
import pandas as pd

from .anomaly import anomaly_features, fit_norms
from .config import first_test_day
from .features import complete_days
from .models import average, blend, night_mix
from .neighbours import neighbour_forecast
from .nightpath import fit_night_path, night_features


def fitted_inputs(train, test, cfg):
    """Add the inputs that are fitted, using the training rows only: the renewable anomaly (seasonal
    norms), the night trend (the usual move from the last price of the day before) and the forecast of
    the neighbours' price. Returns train and test."""
    norms = fit_norms(train)
    train, test = anomaly_features(train, norms, cfg), anomaly_features(test, norms, cfg)
    path = fit_night_path(train, cfg)
    train, test = night_features(train, path, cfg), night_features(test, path, cfg)
    return neighbour_forecast(train, test, cfg)


def backtest_days(features, cfg):
    """The delivery days a backtest may use: complete ones, up to test_end if config.yaml sets it."""
    data = complete_days(features)
    if cfg.get("test_end"):
        data = data[data["delivery_date"] <= pd.Timestamp(cfg["test_end"])]
    return data


def run_backtest(features, cfg, models, averages=None, blends=None, night_mixes=None):
    """Run every model over the test window.

    `models` maps a name to a function returning a fresh, unfitted model. `averages` maps a name to the
    models averaged under it, so nothing is fitted twice. `blends` maps a name to (main, other, weight),
    made after the averages. `night_mixes` maps a name to (main, other): `other` mixed into the first hours
    of each day of `main`, made last. Returns one row per model and delivery hour: model, p10, p50, p90,
    actual, delivery_date and hour.
    """
    data = backtest_days(features, cfg)
    day = data["delivery_date"]
    last_day = day.max()
    step = pd.Timedelta(days=cfg["refit_every_days"])
    window = pd.Timedelta(days=cfg["train_window_days"])

    out = []
    block = first_test_day(cfg, last_day)
    while block <= last_day:
        train = data[(day >= block - window) & (day < block)]
        test = data[(day >= block) & (day < block + step)]
        if len(test):
            train, test = fitted_inputs(train, test, cfg)
            forecasts = {name: make_model().fit(train).predict(test) for name, make_model in models.items()}
            for name, parts in (averages or {}).items():
                forecasts[name] = average([forecasts[part] for part in parts])
            for name, (main, other, weight) in (blends or {}).items():
                forecasts[name] = blend(forecasts[main], forecasts[other], weight)
            for name, (main, other) in (night_mixes or {}).items():
                forecasts[name] = night_mix(forecasts[main], forecasts[other], test, cfg)
            for name, pred in forecasts.items():
                pred["model"] = name
                pred["actual"] = test["price"]
                pred["delivery_date"] = test["delivery_date"]
                pred["hour"] = test["hour"]
                out.append(pred.reset_index())
            print(f"  trained to {block.date()} on {train['delivery_date'].nunique()} days, "
                  f"forecast {test['delivery_date'].nunique()} days", flush=True)
        block += step
    return pd.concat(out, ignore_index=True)
