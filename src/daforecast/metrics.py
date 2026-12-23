"""Accuracy, rank and spread measures for a set of predictions."""
import numpy as np
import pandas as pd


def pinball(actual, pred, q):
    """Pinball loss for a percentile forecast; lower is better."""
    diff = actual - pred
    return np.maximum(q * diff, (q - 1) * diff).mean()


def coverage(pred, low="p10", high="p90"):
    """Share of actual prices that fell inside a band. An honest P10 to P90 band scores 0.80."""
    return ((pred["actual"] >= pred[low]) & (pred["actual"] <= pred[high])).mean()


def shape_by_day(pred):
    """One row per delivery day: does the forecast put the cheap and dear hours in the right places?"""
    rows = []
    for day, hours in pred.groupby("delivery_date"):
        actual, forecast = hours["actual"], hours["p50"]
        cheap_hits = len(set(actual.nsmallest(3).index) & set(forecast.nsmallest(3).index))
        dear_hits = len(set(actual.nlargest(3).index) & set(forecast.nlargest(3).index))
        spread_gap = (forecast.max() - forecast.min()) - (actual.max() - actual.min())
        rows.append({"delivery_date": day,
                     "rank_corr": actual.corr(forecast, method="spearman"),
                     "hit_rate": (cheap_hits + dear_hits) / 6,
                     "spread_gap": spread_gap})
    return pd.DataFrame(rows).set_index("delivery_date")


def score(pred, naive_mae=None):
    """Headline numbers for one model's predictions."""
    pred = pred.dropna(subset=["actual", "p50"])
    error = pred["p50"] - pred["actual"]
    shape = shape_by_day(pred)
    out = {
        "days": pred["delivery_date"].nunique(),
        "mae": error.abs().mean(),
        "rmse": np.sqrt((error ** 2).mean()),
        "bias": error.mean(),
        "rmae": error.abs().mean() / naive_mae if naive_mae else np.nan,   # below 1 beats naive
        "rank_corr": shape["rank_corr"].mean(),             # daily Spearman, forecast hours against actual
        "top3_bottom3_hit": shape["hit_rate"].mean(),       # share of the 3 cheapest + 3 dearest hours found
        "spread_error": shape["spread_gap"].abs().mean(),   # daily max-min spread, forecast against actual
        "spread_bias": shape["spread_gap"].mean(),
        "coverage": np.nan,
        "pinball": np.nan,
    }
    if pred["p10"].notna().all():
        out["coverage"] = coverage(pred)                    # target 0.80
        losses = [pinball(pred["actual"], pred[col], q) for col, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))]
        out["pinball"] = np.mean(losses)
    return out


def score_all(predictions):
    """One row of scores per model."""
    naive = predictions[predictions["model"] == "naive"]
    naive_mae = (naive["p50"] - naive["actual"]).abs().mean() if len(naive) else None
    rows = {name: score(pred, naive_mae) for name, pred in predictions.groupby("model")}
    return pd.DataFrame(rows).T.sort_values("mae")


def mae_by(predictions, column):
    """MAE of every model grouped by a column of predictions, e.g. "hour"."""
    error = (predictions["p50"] - predictions["actual"]).abs()
    return error.groupby([predictions[column], predictions["model"]], observed=True).mean().unstack("model")


def mae_by_price_level(predictions):
    """MAE where the actual price was negative, ordinary or high. Shows where each model fails."""
    level = pd.cut(predictions["actual"], [-np.inf, 0, 150, np.inf], labels=["below 0", "0 to 150", "above 150"])
    out = mae_by(predictions.assign(level=level), "level")
    out["hours"] = level.value_counts() / predictions["model"].nunique()
    return out


def worst_days(pred, n=5):
    """The delivery days where one model's mean absolute error was largest."""
    pred = pred.assign(abs_error=(pred["p50"] - pred["actual"]).abs())
    by_day = pred.groupby("delivery_date")
    out = pd.DataFrame({
        "mae": by_day["abs_error"].mean(),
        "actual_mean": by_day["actual"].mean(), "forecast_mean": by_day["p50"].mean(),
        "actual_max": by_day["actual"].max(), "forecast_max": by_day["p50"].max(),
        "actual_min": by_day["actual"].min(), "forecast_min": by_day["p50"].min(),
    })
    return out.sort_values("mae", ascending=False).head(n).round(1)
