"""Builds data/fuel_prices.csv from daily price files downloaded from an exchange data site.

    python tools/make_fuel_csv.py --uka CMH25.csv CMZ25.csv CMZ26.csv --gas NBP_front_month.csv

Each input needs a date in its first column and a Close column; a title line above the header and a
note line at the bottom are skipped. List futures contracts in expiry order: for each day the first
file that has a price wins, so a contract is used until it expires and then the next one takes over.
Gas is expected in pence per therm and carbon in GBP per tonne. The output is not committed: check
you are allowed to share prices before you put them in a repo.
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def read_closes(path):
    """Daily closes from one file, indexed by date."""
    lines = Path(path).read_text().splitlines()
    header = next(i for i, line in enumerate(lines) if "Close" in line)
    df = pd.read_csv(path, skiprows=header)
    df["date"] = pd.to_datetime(df.iloc[:, 0], errors="coerce")      # the note line at the bottom has no date
    df = df.dropna(subset=["date", "Close"])
    return df.set_index("date")["Close"].astype(float)


def splice(paths):
    """One series from several contracts: for each day, the first file that has a price."""
    out = read_closes(paths[0])
    for path in paths[1:]:
        out = out.combine_first(read_closes(path))
    return out.sort_index()


def main():
    """Read the file names from the command line and write the fuel price file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gas", nargs="+", default=[], help="files of gas closes, pence per therm")
    parser.add_argument("--uka", nargs="+", default=[], help="files of UK allowance closes, GBP per tonne")
    parser.add_argument("--out", default=str(ROOT / "data" / "fuel_prices.csv"))
    args = parser.parse_args()

    columns = {}
    if args.gas:
        columns["gas_p_therm"] = splice(args.gas)
    if args.uka:
        columns["uka_gbp_t"] = splice(args.uka)
    table = pd.DataFrame(columns).rename_axis("date")
    table.to_csv(args.out)
    for name, series in columns.items():
        gaps = series.index.to_series().diff().dt.days
        print(f"{name}: {len(series)} days, {series.index.min().date()} to {series.index.max().date()}, "
              f"longest gap {int(gaps.max())} days")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
