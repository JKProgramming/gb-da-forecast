"""One parquet file per data source, so reruns do not hit the public APIs again."""
import json
import time
from pathlib import Path

import pandas as pd
import requests

HEADERS = {"User-Agent": "gb-da-forecast"}


def get(url, params=None, tries=5):
    """HTTP GET that retries with a longer pause each time, then gives up with a RuntimeError naming the address."""
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=120)
            if r.status_code == 200:
                return r
            error = RuntimeError(f"HTTP {r.status_code} from {url}")
        except requests.RequestException as e:
            error = RuntimeError(f"no answer from {url} ({type(e).__name__})")
        time.sleep(2 + 4 * attempt)
    raise error


def chunks(start, end, days):
    """Split start..end into back-to-back windows of `days` days, as (from, to) pairs."""
    out = []
    a = pd.Timestamp(start).normalize()
    end = pd.Timestamp(end).normalize() + pd.Timedelta(days=1)
    while a < end:
        b = min(a + pd.Timedelta(days=days), end)
        out.append((a, b))
        a = b
    return out


def cached(name, fetch, start, end, cache_dir, key, refresh=False):
    """fetch(start, end), read from <cache_dir>/<name>.parquet when that file already covers the dates.

    If the file stops short of `end`, or `refresh` is set, the last days are downloaded again (three days of
    overlap, for late rows) and appended. `key` names the columns that identify a row; the newer download wins
    a duplicate. A json file beside the parquet records the dates covered. If that download fails the file is
    returned as it stands, with a warning, so a source that is down does not stop a forecast."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    file = cache_dir / f"{name}.parquet"
    note = cache_dir / f"{name}.json"
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()

    have = json.loads(note.read_text()) if file.exists() and note.exists() else None
    if have and pd.Timestamp(have["start"]) <= start:
        df = pd.read_parquet(file)
        if pd.Timestamp(have["end"]) >= end and not refresh:
            return df
        tail_from = min(pd.Timestamp(have["end"]), end) - pd.Timedelta(days=3)
        end = max(pd.Timestamp(have["end"]), end)
        print(f"  downloading {name} from {tail_from.date()}", flush=True)
        try:
            new = fetch(tail_from, end)
        except (RuntimeError, ValueError, KeyError) as problem:
            # the source is down, refusing requests or answering with something that is not data
            print(f"WARNING: {name} was not refreshed ({problem}); using {file.name} as last downloaded")
            return df
        df = pd.concat([df, new], ignore_index=True)
        start = pd.Timestamp(have["start"])
    else:
        print(f"  downloading {name} from {start.date()}", flush=True)
        df = fetch(start, end)

    df = df.drop_duplicates(key, keep="last").reset_index(drop=True)
    df.to_parquet(file, index=False)
    note.write_text(json.dumps({"start": str(start.date()), "end": str(end.date())}))
    return df
