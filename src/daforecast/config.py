"""Reads config.yaml."""
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]      # the repo folder (the package is installed with pip -e)


def load_config(path=None):
    """Read config.yaml into a dict. Adds cfg["root"], the repo folder, so other modules can find data/."""
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if cfg["target_source"] not in ("n2ex", "csv"):
        raise ValueError("target_source must be n2ex or csv")
    if cfg["target_mode"] not in ("ratio", "change", "level"):
        raise ValueError("target_mode must be ratio, change or level")
    cfg["root"] = str(path.resolve().parent)
    return cfg


def first_test_day(cfg, last_day):
    """Start of the test window: test_start if config.yaml sets it, otherwise test_months before the last
    delivery day that has a price."""
    if cfg.get("test_start"):
        return pd.Timestamp(cfg["test_start"])
    return (pd.Timestamp(last_day) - pd.DateOffset(months=cfg["test_months"])).normalize()
