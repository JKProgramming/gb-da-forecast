"""Gas and carbon prices.

Open defaults: gas is National Gas "SAP, Actual Day", which tracks NBP day-ahead closely; carbon is the flat
assumption in config.yaml. Your own settlements replace either: put them in the file named by fuel_csv in
config.yaml, with a date column and gas_p_therm and/or uka_gbp_t."""
import io
from pathlib import Path

import pandas as pd

from .cache import chunks, get

SAP_URL = "https://data.nationalgas.com/api/find-gas-data-download"
P_THERM_TO_GBP_MWH = 0.341      # pence per therm x 0.341 = GBP per MWh thermal


def fetch_sap(start, end):
    """Gas system average price per gas day, in p/kWh as published. A gas day runs 05:00 to 05:00, so
    publish_time is 06:00 UTC on the following day."""
    frames = []
    for a, b in chunks(start - pd.Timedelta(days=10), end, 90):
        params = {"ids": "PUBOB603", "dateFrom": str(a.date()), "dateTo": str(b.date()), "dateType": "GASDAY",
                  "latestFlag": "Y", "applicableFor": "Y", "type": "CSV"}
        frames.append(pd.read_csv(io.StringIO(get(SAP_URL, params).text)))
    raw = pd.concat(frames, ignore_index=True)
    gas_day = pd.to_datetime(raw["Applicable For"], format="%d/%m/%Y", utc=True)
    out = pd.DataFrame({"valid_time": gas_day, "publish_time": gas_day + pd.Timedelta(hours=30),
                        "gas_p_kwh": pd.to_numeric(raw["Value"], errors="coerce")})
    return out.dropna().drop_duplicates("valid_time", keep="last").sort_values("valid_time").reset_index(drop=True)


def load_fuel(sap, cfg):
    """One row per day: gas in GBP/MWh thermal and carbon in GBP/tCO2 (allowance + Carbon Price Support).

    A day with no settlement in the CSV keeps the last one: right over a weekend, wrong over months, so a series
    that stops well before the gas data ends gets a warning."""
    fuel = pd.DataFrame({"valid_time": sap["valid_time"],
                         "publish_time": sap["publish_time"],
                         "gas": sap["gas_p_kwh"] * 10.0})               # p/kWh x 10 = GBP/MWh
    fuel["uka"] = cfg["uka_gbp_t"]

    if cfg.get("fuel_csv"):
        csv = Path(cfg["root"]) / cfg["fuel_csv"]
        own = pd.read_csv(csv, parse_dates=["date"]).sort_values("date")
        own["valid_time"] = own["date"].dt.tz_localize("UTC")
        if "gas_p_therm" in own:
            gas = own.dropna(subset=["gas_p_therm"])
            fuel = pd.DataFrame({"valid_time": gas["valid_time"],
                                 "publish_time": gas["valid_time"] + pd.Timedelta(hours=18),    # evening settlement
                                 "gas": gas["gas_p_therm"] * P_THERM_TO_GBP_MWH,
                                 "uka": cfg["uka_gbp_t"]})
        if "uka_gbp_t" in own:
            uka = own.dropna(subset=["uka_gbp_t"])[["valid_time", "uka_gbp_t"]]
            # the last settlement on or before each day
            fuel = pd.merge_asof(fuel.sort_values("valid_time"), uka, on="valid_time")
            fuel["uka"] = fuel["uka_gbp_t"].fillna(cfg["uka_gbp_t"])
            days_stale = (fuel["valid_time"].max() - uka["valid_time"].max()).days
            if days_stale > 10:
                print(f"WARNING: carbon prices in {csv.name} stop on {uka['valid_time'].max().date()}; "
                      f"the {days_stale} days after that reuse the last price")

    fuel["carbon"] = fuel["uka"] + cfg["carbon_price_support"]
    return fuel[["valid_time", "publish_time", "gas", "carbon"]].sort_values("publish_time").reset_index(drop=True)
