"""Build eba_hourly_wide.csv.gz from the EIA-930 bulk file (EBA.zip).

EBA.txt has one JSON series per line, so we stream it line by line and never
unzip the 4.5 GB text file or hold it in memory.

Kept (hourly UTC, .H series only, 20 BAs, 2024-01-01 00h to 2025-12-31 23h):
  EBA.<BA>-ALL.{D,DF,NG,TI}.H       BA-wide demand, forecast, generation, interchange (MWh)
  EBA.<BA>-ALL.NG.<FUEL>.H          generation by fuel (MWh)
  EBA.<BA>.CO2.EM.<FUEL>.H          CO2 emissions by fuel (metric tons). The file has no
                                    EBA.<BA>.CO2.EM.H total, so CO2_EM = sum of the fuel
                                    series that BA reports (empty if any of them is missing).
Skipped: sub-zone series, local-time copies (.HL), interchange pairs, other BAs.
Missing values stay empty. Hours absent from the source become empty rows.
"""
import json
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

ZIP = sys.argv[1] if len(sys.argv) > 1 else str(Path.home() / "Downloads/EBA.zip")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path.home() / "Downloads/eba_hourly_wide.csv.gz"
BAS = ["PJM", "MISO", "ERCO", "SWPP", "SOCO", "CISO", "TVA", "NYIS", "FPL", "ISNE",
       "DUK", "CPLE", "BPAT", "FPC", "PACE", "PSCO", "NEVP", "LGEE", "AZPS", "SRP"]
FUELS = ["SUN", "WND", "WAT", "NUC", "NG", "COL", "OTH"]
BA_RE = "|".join(BAS)
MWH = re.compile(rf"^EBA\.({BA_RE})-ALL\.(D|DF|TI|NG)(?:\.({'|'.join(FUELS)}))?\.H$")
CO2 = re.compile(rf"^EBA\.({BA_RE})\.CO2\.EM\.([A-Z]+)\.H$")

rows = []
with zipfile.ZipFile(ZIP) as z, z.open("EBA.txt") as f:
    for line in f:
        head = line[:80]
        if b"-ALL." not in head and b".CO2.EM." not in head:  # skip before json parse
            continue
        s = json.loads(line)
        sid = s.get("series_id", "")
        if m := MWH.match(sid):
            ba, metric, fuel = m.groups()
            col = f"NG_{fuel}" if fuel else metric
        elif m := CO2.match(sid):
            ba, col = m[1], f"CO2_{m[2]}"
        else:
            continue
        for ts, v in s["data"]:
            if "20240101T00" <= ts <= "20251231T23":
                rows.append((ba, ts, col, None if v is None else float(v)))

long = pd.DataFrame(rows, columns=["ba", "timestamp_utc", "col", "value"])
long["timestamp_utc"] = pd.to_datetime(long["timestamp_utc"], format="%Y%m%dT%H")
wide = long.pivot_table(index=["ba", "timestamp_utc"], columns="col", values="value",
                        aggfunc="first", dropna=False)

# Full hourly grid per BA, so hours missing from the source show as empty rows.
grid = pd.MultiIndex.from_product(
    [BAS, pd.date_range("2024-01-01 00:00", "2025-12-31 23:00", freq="h")],
    names=["ba", "timestamp_utc"])
wide = wide.reindex(grid)

# CO2 total from the fuel series each BA actually reports.
co2 = wide.filter(like="CO2_")
reported = co2.notna().groupby(level="ba").transform("any")
wide["CO2_EM"] = co2.fillna(0).sum(axis=1).where(~(co2.isna() & reported).any(axis=1))
wide.loc[~reported.any(axis=1), "CO2_EM"] = float("nan")  # BA with no CO2 data at all

cols = ["D", "DF", "NG", "TI"] + [f"NG_{f}" for f in FUELS] + ["CO2_EM"]
wide = wide.reindex(columns=cols).reset_index()

assert len(wide) == len(BAS) * 17544 and not wide.duplicated(["ba", "timestamp_utc"]).any()
wide.to_csv(OUT, index=False, float_format="%.0f", compression="gzip",
            date_format="%Y-%m-%dT%H")

print(f"path: {OUT}")
print(f"size: {OUT.stat().st_size / 1e6:.1f} MB")
print(f"total rows: {len(wide):,}")
print("rows per BA:", wide["ba"].value_counts().to_dict())
print("\n% missing per column per BA:")
print(wide.drop(columns="timestamp_utc").groupby("ba").agg(lambda c: c.isna().mean() * 100)
      .round(2).to_string())
