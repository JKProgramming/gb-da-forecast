"""Renewable anomaly: how windy and sunny a forecast hour is against normal for that month and hour.

Uses load factor (output / capacity), not MW, as capacity grows. Norms are fitted on the training window only.
"""
ANOMALY_FEATURES = ["anom_gb", "anom_eu", "anom_combined", "anom_range_day", "anom_evening_peak",
                    "solar_anom_midday", "eu_cold_still"]
LOAD_FACTORS = ["gb_lf", "eu_lf", "gb_solar_lf"]


def fit_norms(train):
    """Mean and standard deviation of each load factor by (month, hour), from the training rows."""
    norms = train.groupby(["month", "hour"])[LOAD_FACTORS].agg(["mean", "std"])
    norms.columns = [f"norm_{name}_{stat}" for name, stat in norms.columns]
    return norms.reset_index()


def anomaly_features(x, norms, cfg):
    """x with the anomaly columns added: six in standard deviations from the norm, eu_cold_still in degrees x SDs."""
    out = x.reset_index().merge(norms, on=["month", "hour"], how="left").set_index("valid_time")

    def z_score(name):
        """Standard deviations from that month and hour's norm."""
        mean, std = out[f"norm_{name}_mean"], out[f"norm_{name}_std"]
        std = std.where(std > 1e-6)             # no spread, e.g. solar at night: call it no anomaly
        return ((out[name] - mean) / std).fillna(0.0)

    out["anom_gb"] = z_score("gb_lf")
    out["anom_eu"] = z_score("eu_lf")
    solar = z_score("gb_solar_lf")
    w = cfg["gb_weight"]
    out["anom_combined"] = w * out["anom_gb"] + (1 - w) * out["anom_eu"]
    # cold and still next door: heating need x how far wind and solar are below normal; zero unless both hold
    out["eu_cold_still"] = out["eu_heating"] * (-out["anom_eu"]).clip(lower=0)

    # day-level readings, the same on every row of the delivery day
    day = out["delivery_date"]
    combined = out["anom_combined"]
    out["anom_range_day"] = combined.groupby(day).transform("max") - combined.groupby(day).transform("min")
    evening = combined.where(out["hour"].between(16, 19))
    out["anom_evening_peak"] = evening.groupby(day).transform("mean")
    midday = solar.where(out["hour"].between(11, 14))
    out["solar_anom_midday"] = midday.groupby(day).transform("mean")
    return out.drop(columns=[c for c in out.columns if c.startswith("norm_")])
