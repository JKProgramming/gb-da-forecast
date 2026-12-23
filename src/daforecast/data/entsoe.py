"""Day-ahead capacity auctions of GB's interconnectors, from the ENTSO-E Transparency Platform.

Since January 2021 the cables to France, the Netherlands, Belgium and Denmark auction capacity each morning
before the GB power auction, so the price paid is the market's view of the price gap, set minutes before the
gate. The Norwegian cable has no such auction. Needs a free key (transparency.entsoe.eu) as ENTSOE_TOKEN in
the environment or in .env beside config.yaml; read only when capacity_auctions is on in config.yaml."""
import os
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from ..timeutil import UK_TZ, delivery_date
from .cache import HEADERS, chunks

API = "https://web-api.tp.entsoe.eu/api"
GB = "10YGB----------A"
# cable: (its GB end, its far end) as ENTSO-E codes them. Each French cable has a code of its own
CABLES = {
    "IFA": ("10Y1001C--00098F", "10YFR-RTE------C"),
    "IFA2": ("17Y0000009369493", "10YFR-RTE------C"),
    "ElecLink": ("11Y0-0000-0265-K", "10YFR-RTE------C"),
    "BritNed": (GB, "10YNL----------L"),
    "Nemo": (GB, "10YBE----------2"),
    "Viking": (GB, "10YDK-1--------W"),
}
COUNTRY = {"IFA": "fr", "IFA2": "fr", "ElecLink": "fr", "BritNed": "nl", "Nemo": "be", "Viking": "dk"}
# allocation results (A25) of the daily (A01) explicit (A02) auctions: capacity allocated (B05)
QUERY = {"documentType": "A25", "businessType": "B05", "auction.Type": "A02", "contract_MarketAgreement.Type": "A01"}
KEY = ["valid_time", "cable", "direction"]


def read_token(root):
    """The API key: the ENTSOE_TOKEN environment variable, else the ENTSOE_TOKEN line of <root>/.env; None if
    neither."""
    token = os.environ.get("ENTSOE_TOKEN", "").strip()
    env_file = Path(root) / ".env"
    if not token and env_file.exists():
        for line in env_file.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "ENTSOE_TOKEN":
                token = value.strip().strip("'\"")
    return token or None


def ask(params, token, tries=4):
    """One request: the XML, or None when ENTSO-E has no data for the period. The key is in the web address that
    the HTTP library quotes in its errors, so a failure is reported by its kind only."""
    for attempt in range(tries):
        try:
            r = requests.get(API, params={**params, "securityToken": token}, headers=HEADERS, timeout=180)
        except requests.RequestException as e:
            problem = type(e).__name__
        else:
            if r.status_code == 200:
                return r.text
            if "No matching data found" in r.text:
                return None
            if r.status_code == 401:
                raise RuntimeError("ENTSO-E did not accept the key in ENTSOE_TOKEN")
            problem = f"HTTP {r.status_code}"
        time.sleep(3 + 5 * attempt)
    raise RuntimeError(f"ENTSO-E capacity auctions: request failed ({problem})")


def parse(xml, cable, direction):
    """The rows of one answer: (UTC time, cable, direction, MW allocated, EUR per MW per hour).

    ENTSO-E compresses these results (curve type A03): a point is left out when it repeats the one before. Each
    missing position is filled with the last point given; without this a third of the hours look empty."""
    rows = []
    for period in ET.fromstring(xml).iterfind(".//{*}Period"):
        start = pd.Timestamp(period.findtext("{*}timeInterval/{*}start"))
        end = pd.Timestamp(period.findtext("{*}timeInterval/{*}end"))
        step = pd.Timedelta(period.findtext("{*}resolution"))
        given = {}
        for point in period.iterfind("{*}Point"):
            price = point.findtext("{*}price.amount")
            given[int(point.findtext("{*}position"))] = (float(point.findtext("{*}quantity")),
                                                         float(price) if price else float("nan"))
        last = None
        for position in range(1, int((end - start) / step) + 1):
            last = given.get(position, last)
            if last is not None:
                rows.append((start + (position - 1) * step, cable, direction, last[0], last[1]))
    return rows


def fetch_capacity(start, end, token):
    """Auction results of every cable in both directions: valid_time (UTC), cable, direction ("in" is into GB),
    mw and price in EUR per MW per hour.

    One request per cable, direction and year, six at a time; a request takes about 25 seconds however short
    its period."""
    jobs = []
    for a, b in chunks(start - pd.Timedelta(days=2), end, 365):        # two days extra for the look-back
        period = {"periodStart": f"{a:%Y%m%d%H%M}", "periodEnd": f"{b:%Y%m%d%H%M}"}
        for cable, (gb_end, far_end) in CABLES.items():
            jobs.append((cable, "in", {**QUERY, **period, "in_Domain": gb_end, "out_Domain": far_end}))
            jobs.append((cable, "out", {**QUERY, **period, "in_Domain": far_end, "out_Domain": gb_end}))

    def rows_of(job):
        """Download and read one cable, direction and year."""
        cable, direction, params = job
        xml = ask(params, token)
        return parse(xml, cable, direction) if xml else []

    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = [row for answer in pool.map(rows_of, jobs) for row in answer]
    out = pd.DataFrame(rows, columns=["valid_time", "cable", "direction", "mw", "price"])
    out["valid_time"] = pd.to_datetime(out["valid_time"], utc=True).dt.floor("h")
    # one row per hour: a day on the edge of two requests comes back in both, and should a cable ever
    # sell half hours they are averaged
    return out.groupby(KEY, as_index=False)[["mw", "price"]].mean()


def add_result_time(capacity, result_time):
    """Add publish_time: the UK clock time on the day before delivery by which each cable's result is public
    (`result_time` is capacity_result_time in config.yaml)."""
    day_before = delivery_date(capacity["valid_time"]) - pd.Timedelta(days=1)
    clock = pd.to_timedelta(capacity["cable"].map(result_time) + ":00")
    out = capacity.copy()
    out["publish_time"] = (day_before + clock).dt.tz_localize(UK_TZ).dt.tz_convert("UTC")
    return out
