"""Command line: daforecast fetch | backtest | predict --date YYYY-MM-DD | compare --date YYYY-MM-DD

Each command except fetch prints a summary, writes its files to outputs/ and opens them unless --no-open.
"""
import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")       # the command line writes charts straight to files

from .backtest import backtest_days, fitted_inputs, run_backtest
from .config import load_config
from .data.sources import load_sources
from .features import build_features
from .metrics import mae_by, mae_by_price_level, score_all, worst_days
from .models import (MAIN_TARGETS, ExtraTreesModel, GBMQuantileModel, LassoModel, MatchedDaysModel, NaiveModel,
                     SimilarDaysModel)
from .plots import save_all, save_day
from .predict import compare_day, predict_day
from .report import backtest_page, compare_text, day_page, forecast_text, scores_text, show
from .timeutil import UK_TZ, cutoff_utc


MAIN = "gbm"        # name of the main forecast: the mean of the boosted trees fitted to MAIN_TARGETS, with a share
                    # of Extra-Trees mixed in when extra_trees_weight is above 0, and a share of the matched days
                    # mixed into the first hours of each day when night_mix_weight is above 0


def all_models(cfg):
    """The models compared in the backtest. The boosted trees run on all three targets."""
    models = {
        "naive": NaiveModel,
        "similar_days": lambda: SimilarDaysModel(cfg),
        "matched_days": lambda: MatchedDaysModel(cfg),
        "lasso": lambda: LassoModel(cfg),
        "gbm_ratio": lambda: GBMQuantileModel(cfg, "ratio"),
        "gbm_change": lambda: GBMQuantileModel(cfg, "change"),
        "gbm_level": lambda: GBMQuantileModel(cfg, "level"),
    }
    if cfg["extra_trees_weight"] > 0:
        models["extra_trees"] = lambda: ExtraTreesModel(cfg)
    return models


def backtest(cfg):
    """Run every model over the test window and write the results to outputs/. Returns the page to open."""
    out_dir = Path(cfg["root"]) / "outputs"
    out_dir.mkdir(exist_ok=True)
    features = build_features(load_sources(cfg), cfg)
    print("Walk-forward backtest: one line for each retrain")
    # each step that is switched on takes the name of the main forecast, and the step before keeps its own
    trees = ["gbm_" + target_mode for target_mode in MAIN_TARGETS]
    mixed = cfg["night_mix_weight"] > 0
    before_mix = "gbm_trees" if mixed else MAIN
    averages, blends = {before_mix: trees}, None
    if cfg["extra_trees_weight"] > 0:
        averages = {"gbm_boosted": trees}
        blends = {before_mix: ("gbm_boosted", "extra_trees", cfg["extra_trees_weight"])}
    night_mixes = {MAIN: ("gbm_trees", "matched_days")} if mixed else None
    predictions = run_backtest(features, cfg, all_models(cfg), averages, blends, night_mixes)
    predictions.to_parquet(out_dir / "predictions.parquet", index=False)

    scores = score_all(predictions)
    scores.round(3).to_csv(out_dir / "results.csv")
    mae_by(predictions, "hour").round(2).to_csv(out_dir / "mae_by_hour.csv")
    month = predictions["delivery_date"].dt.strftime("%Y-%m")
    mae_by(predictions.assign(month=month), "month").round(2).to_csv(out_dir / "mae_by_month.csv")
    mae_by_price_level(predictions).round(2).to_csv(out_dir / "mae_by_price_level.csv")
    worst_days(predictions[predictions["model"] == MAIN]).to_csv(out_dir / "worst_days.csv")

    # feature importance from one fit of the ratio model on the newest training window
    days = backtest_days(features, cfg)
    newest = days[days["delivery_date"] > days["delivery_date"].max() - pd.Timedelta(days=cfg["train_window_days"])]
    newest, _ = fitted_inputs(newest, newest.tail(24), cfg)
    importance = GBMQuantileModel(cfg, "ratio").fit(newest).importance()
    importance.round(4).to_csv(out_dir / "feature_importance.csv", header=["gain_share"])

    save_all(predictions, importance, out_dir, MAIN)
    charts = ["forecast_weeks.png", "mae_by_hour.png", "feature_importance.png"]
    page = out_dir / "backtest.html"
    page.write_text(backtest_page(scores, predictions, MAIN, charts), encoding="utf-8")
    print("\n" + scores_text(scores, predictions, MAIN))
    print(f"\nSaved in {out_dir}: backtest.html, three charts, results.csv, five more tables and predictions.parquet")
    return [page]


def forecast(day, cfg):
    """Forecast one delivery day, print it and save a table, a chart and a page. Returns the chart and page."""
    table = predict_day(day, cfg)
    made_at = pd.Timestamp.now(tz=UK_TZ).strftime("%Y-%m-%d %H:%M")
    out_dir = Path(cfg["root"]) / "outputs"
    out_dir.mkdir(exist_ok=True)
    name = f"forecast_{day.date()}"
    table.assign(made_at_uk=made_at).to_csv(out_dir / (name + ".csv"))
    title = f"GB day-ahead forecast for {day:%a %d %b %Y}"
    note = (f"Made at {made_at} UK time, using only data published by the {cfg['cutoff_local']} cut-off "
            "the day before.")
    save_day(table, day, title + f", made {made_at} UK time", out_dir / (name + ".png"))
    (out_dir / (name + ".html")).write_text(day_page(table, title, note), encoding="utf-8")
    print("\n" + forecast_text(table, day, made_at, cutoff_utc(day, cfg["cutoff_local"])))
    print(f"\nSaved in {out_dir}: {name}.csv, {name}.png, {name}.html")
    return [out_dir / (name + ".png"), out_dir / (name + ".html")]


def result_name(cfg):
    """What the output calls the actual price: N2EX, unless the prices come from your own file."""
    return "N2EX price" if cfg["target_source"] == "n2ex" else f"price in {cfg['target_csv']}"


def compare(day, cfg):
    """Print a saved forecast against the actual price and save a chart and a page. Returns both."""
    table = compare_day(day, cfg)
    result = result_name(cfg)
    out_dir = Path(cfg["root"]) / "outputs"
    name = f"compare_{day.date()}"
    title = f"GB day-ahead forecast against the {result}, {day:%a %d %b %Y}"
    note = f"Forecast made at {table['made_at_uk'].iloc[0]} UK time. Actual = the {result}."
    save_day(table, day, title, out_dir / (name + ".png"))
    (out_dir / (name + ".html")).write_text(day_page(table, title, note), encoding="utf-8")
    print("\n" + compare_text(table, day, result))
    print(f"\nSaved in {out_dir}: {name}.png, {name}.html")
    return [out_dir / (name + ".png"), out_dir / (name + ".html")]


def main(argv=None):
    """Read the command and run it."""
    parser = argparse.ArgumentParser(prog="daforecast", description="GB day-ahead hourly price forecast")
    parser.add_argument("--config", help="path to config.yaml (default: the one in the repo)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch", help="download or refresh every input into data/cache")
    for name, text in (("backtest", "walk-forward backtest of all models; writes outputs/"),
                       ("predict", "forecast one delivery day; writes forecast_<day>.csv, .png and .html"),
                       ("compare", "a saved forecast against the actual price; writes compare_<day>.png and .html")):
        command = commands.add_parser(name, help=text)
        command.add_argument("--no-open", action="store_true", help="write the files but do not open them")
        if name != "backtest":
            command.add_argument("--date", help="delivery day, YYYY-MM-DD (default: tomorrow)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "fetch":
        load_sources(cfg, refresh=True)
        print("done: data/cache is up to date, apart from any source named in a warning above")
        return
    try:
        if args.command == "backtest":
            files = backtest(cfg)
        else:
            day = pd.Timestamp(args.date) if args.date else pd.Timestamp.now().normalize() + pd.Timedelta(days=1)
            files = compare(day, cfg) if args.command == "compare" else forecast(day, cfg)
    except RuntimeError as problem:
        # an input or the result is not out yet: say which, without a traceback
        raise SystemExit(f"stopped: {problem}")
    if not args.no_open:
        show(files)


if __name__ == "__main__":
    main()
