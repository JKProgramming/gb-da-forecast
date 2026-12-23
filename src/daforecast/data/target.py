"""The price being forecast: the Nord Pool N2EX GB hourly day-ahead price, which NESO publishes (NESO Open Data
Licence), as the open stand-in for EPEX's licensed history. Same delivery hours, gate 30 minutes after EPEX.
Set target_source: csv in config.yaml to train on a file of EPEX prices."""
import pandas as pd

from ..timeutil import UK_TZ, delivery_date
from .cache import get

NESO_SQL = "https://api.neso.energy/api/3/action/datastore_search_sql"
N2EX_TABLE = "4f27eea5-7038-4f73-9740-e3e4ad47c26a"
RESULT_TIME = "10:00"       # UK time on the day before delivery, by when the result is out


def add_publish_time(df):
    """Stamp each hourly price with the time its auction result became public."""
    local = delivery_date(df["valid_time"]) - pd.Timedelta(days=1) + pd.Timedelta(RESULT_TIME + ":00")
    df["publish_time"] = local.dt.tz_localize(UK_TZ).dt.tz_convert("UTC")
    return df.sort_values("valid_time").drop_duplicates("valid_time", keep="last").reset_index(drop=True)


def fetch_n2ex(start, end):
    """Hourly N2EX prices in GBP/MWh. The table's Date and Delivery Period are in UTC."""
    date_from = (start - pd.Timedelta(days=1)).date()
    date_to = (end + pd.Timedelta(days=2)).date()
    rows = []
    page = 30000
    while True:
        sql = (f'SELECT "Date","Delivery Period","Price" FROM "{N2EX_TABLE}" '
               f"WHERE \"Date\" >= '{date_from}' AND \"Date\" <= '{date_to}' "
               f'ORDER BY "_id" LIMIT {page} OFFSET {len(rows)}')
        batch = get(NESO_SQL, {"sql": sql}).json()["result"]["records"]
        rows += batch
        if len(batch) < page:
            break
    df = pd.DataFrame(rows)
    hour_start = df["Delivery Period"].str.slice(0, 5)          # "22:00 - 23:00" gives "22:00"
    df["valid_time"] = pd.to_datetime(df["Date"] + " " + hour_start, utc=True)
    df["price"] = pd.to_numeric(df["Price"], errors="coerce")
    return add_publish_time(df[["valid_time", "price"]].dropna())


def read_csv_target(path):
    """Your own hourly prices: columns valid_time_utc (start of the delivery hour) and price (GBP/MWh)."""
    df = pd.read_csv(path)
    df["valid_time"] = pd.to_datetime(df["valid_time_utc"], utc=True)
    return add_publish_time(df[["valid_time", "price"]].dropna())
