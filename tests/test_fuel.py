"""Fuel prices: the open defaults, and your own file taking over only the columns it has."""
import pandas as pd

from daforecast.data.fuel import P_THERM_TO_GBP_MWH, load_fuel


def sap(days=10):
    """Made-up gas prices in the shape fetch_sap returns: 3 p/kWh, one row per gas day."""
    day = pd.date_range("2025-06-01", periods=days, freq="D", tz="UTC")
    return pd.DataFrame({"valid_time": day, "publish_time": day + pd.Timedelta(hours=30), "gas_p_kwh": 3.0})


def with_file(cfg, tmp_path, text):
    """A copy of the config that points at a fuel file holding `text`."""
    (tmp_path / "fuel.csv").write_text(text)
    return dict(cfg, root=str(tmp_path), fuel_csv="fuel.csv")


def test_open_default(cfg):
    fuel = load_fuel(sap(), dict(cfg, fuel_csv=None))
    assert (fuel["gas"] == 30.0).all()                                  # 3 p/kWh = 30 GBP/MWh
    assert (fuel["carbon"] == cfg["uka_gbp_t"] + cfg["carbon_price_support"]).all()


def test_carbon_file_keeps_the_open_gas(cfg, tmp_path):
    own = with_file(cfg, tmp_path, "date,uka_gbp_t\n2025-06-03,40\n2025-06-06,60\n")
    fuel = load_fuel(sap(), own).set_index("valid_time")
    support = cfg["carbon_price_support"]
    assert (fuel["gas"] == 30.0).all()
    assert fuel.loc["2025-06-02", "carbon"].item() == cfg["uka_gbp_t"] + support     # before the file starts
    assert fuel.loc["2025-06-03", "carbon"].item() == 40 + support
    assert fuel.loc["2025-06-05", "carbon"].item() == 40 + support                   # no settlement: last one holds
    assert fuel.loc["2025-06-06", "carbon"].item() == 60 + support


def test_gas_file_replaces_the_open_gas(cfg, tmp_path):
    own = with_file(cfg, tmp_path, "date,gas_p_therm\n2025-06-03,100\n2025-06-04,110\n")
    fuel = load_fuel(sap(), own)
    assert list(fuel["gas"].round(3)) == [round(100 * P_THERM_TO_GBP_MWH, 3), round(110 * P_THERM_TO_GBP_MWH, 3)]
    # an evening settlement is public the same evening, well before the next morning's cut-off
    assert (fuel["publish_time"] - fuel["valid_time"] == pd.Timedelta(hours=18)).all()
