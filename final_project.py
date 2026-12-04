# %% [markdown]
# # Predicting Grid Stress Hours from EIA-930 Data
# **Pattern Recognition, Project 4**
#
# Team: Aarsh Sharma, Krish Patel
#
# Date: December 3, 2026
#
# Every hour, each power grid operator in the US publishes a forecast of how much electricity people will use, and later the actual amount. When actual demand comes in well above the forecast, the operator has to find extra power fast. In this project we try to predict those hours ahead of time, using only information that is known when the forecast is made.
#
# **Summary**
#
# | | |
# |-|-|
# | Question | At forecast time, will this hour's demand come in above the BA's own forecast by more than its usual worst miss (97th percentile of training errors)? |
# | Data | EIA-930 hourly grid data, 20 balancing authorities, Jan 2024 to Dec 2025, 350,880 hours |
# | Split | By time: train Jan 2024 to Jun 2025, validation Jul to Sep 2025, test Oct to Dec 2025 (used once) |
# | Main metric | PR-AUC, because stress hours are rare (about 3%) and accuracy would reward never raising an alert |
# | Best model | Histogram gradient boosting: test PR-AUC 0.351 (95% CI 0.310 to 0.391), against 0.186 for the best simple rule and 0.037 for never alerting |
# | At the chosen threshold | Catches 42.8% of test stress hours, and 33.6% of its alerts are right |
# | Main signal | Forecast errors repeat: yesterday's error at the same hour is the top feature |
# | Main limit | Skill is uneven: strong for BAs with biased forecasts (CISO, NEVP, AZPS), little for the best-forecast BAs (TVA, BPAT, ERCO, MISO) |
#
# Sections:
# 1. Introduction and loading
# 2. Goal and success metric
# 3. Exploratory data analysis, feature engineering and feature selection
# 4. Models
# 5. Evaluation on the test set
# 6. Discussion

# %% [markdown]
# ## 1. Introduction and loading
# ### 1.1 Data source
# The data comes from the U.S. Energy Information Administration (EIA) Open Data bulk download, file **EBA.zip**: https://api.eia.gov/bulk/EBA.zip. It holds the hourly Electric Grid Monitor data (form EIA-930). Every balancing authority (BA) in the lower 48 states reports these numbers to EIA every hour. A balancing authority is the operator that keeps supply and demand equal in its area, for example PJM or ERCOT (called ERCO in the data).
#
# The zip holds one very large text file with every series EIA publishes, so we first made a small file from it (code in section 1.5). The small file keeps 20 large BAs, the years 2024 and 2025, and one row per BA per hour.
#
# | Column | Meaning | Unit |
# |-|-|-|
# | ba | balancing authority code | |
# | timestamp_utc | hour, in UTC | |
# | D | actual demand | MWh |
# | DF | day-ahead demand forecast made by the BA | MWh |
# | NG | net generation | MWh |
# | TI | total interchange, positive means the BA exported power | MWh |
# | NG_SUN, NG_WND, NG_WAT, NG_NUC, NG_NG, NG_COL, NG_OTH | net generation by fuel: solar, wind, hydro, nuclear, natural gas, coal, other | MWh |
# | CO2_EM | CO2 emissions, sum of the fuel series | metric tons |

# %% [markdown]
# **Setup.** The tuned models change a little between scikit-learn versions, and Colab ships an older one. So in Colab the next cell first installs scikit-learn 1.9.1, the version the saved outputs and the numbers in this text come from. Outside Colab it does nothing.

# %%
import subprocess
import sys

try:
    import google.colab  # noqa: F401  (only exists inside Colab)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scikit-learn==1.9.1"], check=True)
except ImportError:
    pass

# %%
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, classification_report,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
SEED = 42
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # colorblind-safe, used in this order
plt.rcParams.update({
    "figure.dpi": 100, "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "axes.prop_cycle": plt.cycler(color=PALETTE), "axes.grid": True, "grid.alpha": 0.3,
})
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
print("python", sys.version.split()[0], "| numpy", np.__version__, "| pandas", pd.__version__,
      "| scikit-learn", sklearn.__version__)

# %% [markdown]
# ### 1.2 Load the data
# The cell below looks for `eba_hourly_wide.csv.gz` next to the notebook. If it is not there, it downloads the file from `DATA_URL`. If that fails, or no link is set, Colab asks you to upload the file.

# %%
import urllib.request

DATA = "eba_hourly_wide.csv.gz"
DATA_URL = "https://raw.githubusercontent.com/aarshsharma2803-stack/eia930-grid-stress-data/main/eba_hourly_wide.csv.gz"
if not os.path.exists(DATA) and DATA_URL:
    try:
        urllib.request.urlretrieve(DATA_URL, DATA)
        print("downloaded", DATA)
    except OSError as e:
        print("download failed, falling back to upload:", e)
if not os.path.exists(DATA):
    from google.colab import files  # only in Colab: pick eba_hourly_wide.csv.gz in the dialog
    files.upload()

raw = pd.read_csv(DATA, parse_dates=["timestamp_utc"])
print(f"{len(raw):,} rows, {raw['ba'].nunique()} balancing authorities")
print("first hour:", raw.timestamp_utc.min(), " last hour:", raw.timestamp_utc.max())
print("rows per BA:", raw.groupby("ba").size().unique())
raw.head()

# %%
raw.describe().T.round(0)

# %% [markdown]
# ### 1.3 Cleaning
# We clean in six steps and count how many values each step touches.
#
# 1. **Impossible demand.** Demand of zero or below, or more than 3 times or less than 0.2 times the BA's median, is a reporting error. We set it to missing.
# 2. **Impossible forecasts.** The same rule for the forecast, using the median forecast.
# 3. **Stuck forecasts.** A forecast that repeats the exact same MWh value for 4 or more hours in a row is a frozen feed, not a real forecast. Set to missing.
# 4. **Demand far from its forecast.** If demand is more than double or less than half of the forecast, one of the two numbers is broken. Real forecast misses for a whole BA are much smaller than that, so we set demand to missing for those hours.
# 5. **Impossible interchange.** Net interchange more than 3 times the BA's median demand is set to missing. (Big exporters like BPAT really do export more than their median demand, so the cutoff has to be loose.)
# 6. **Fuels a BA does not have.** If a fuel column is more than 95% missing for a BA, the BA simply has no plants of that type (for example FPL has no wind series). Those are set to 0.
#
# CO2_EM is dropped. EIA only started the CO2 series in July 2024, so most of it is empty, and emissions are not known at forecast time anyway.
#
# The TVA hour 2024-01-21 06:00 UTC is a good example of step 1 and step 5. Demand is reported as almost 10 million MWh while the hours around it are between 31,704 and 32,167 MWh (see the table below).

# %%
df = raw.drop(columns="CO2_EM").sort_values(["ba", "timestamp_utc"]).reset_index(drop=True)
FUELS = [c for c in df.columns if c.startswith("NG_")]
VALUE_COLS = ["D", "DF", "NG", "TI"] + FUELS
med_D = df.groupby("ba")["D"].transform("median")

tva_window = (df.ba == "TVA") & df.timestamp_utc.between("2024-01-21 04:00", "2024-01-21 08:00")
print("TVA around 2024-01-21 06:00 UTC, before cleaning")
display(df.loc[tva_window, ["ba", "timestamp_utc", "D", "DF", "NG", "TI"]])

steps = []
def set_missing(col, cond, why):
    steps.append((why, col, int((cond & df[col].notna()).sum())))
    df.loc[cond, col] = np.nan

set_missing("D", (df.D <= 0) | (df.D > 3 * med_D) | (df.D < 0.2 * med_D), "1. demand <= 0, or above 3x / below 0.2x the BA median")
med_DF = df.groupby("ba")["DF"].transform("median")
set_missing("DF", (df.DF <= 0) | (df.DF > 3 * med_DF) | (df.DF < 0.2 * med_DF), "2. forecast <= 0, or above 3x / below 0.2x the BA median")
run_id = (df.DF != df.groupby("ba").DF.shift()).cumsum()
set_missing("DF", df.groupby(run_id).DF.transform("size") >= 4, "3. forecast stuck at one value for 4+ hours")
set_missing("D", (df.D > 2 * df.DF) | (df.D < 0.5 * df.DF), "4. demand above 2x or below 0.5x its forecast")
set_missing("TI", df.TI.abs() > 3 * med_D, "5. |interchange| above 3x the BA median demand")

not_reported = df.groupby("ba")[FUELS].transform(lambda s: s.isna().mean()) > 0.95
steps.append(("6. fuel the BA does not report, set to 0", "NG_*", int((not_reported & df[FUELS].isna()).sum().sum())))
df[FUELS] = df[FUELS].mask(not_reported, 0)

pd.DataFrame(steps, columns=["step", "column", "values changed"])

# %% [markdown]
# **Leakage check on the cleaning rules.** The BA medians used in steps 1, 2 and 5 are computed over all 24 months, which includes the validation and test months. The rules are deliberately loose (3 times or 0.2 times the median), so they should only catch impossible values. The cell below recomputes the same rules with medians from the training months only (before July 2025, the split used in section 4) and counts how many values would be flagged differently.

# %%
r = raw.sort_values(["ba", "timestamp_utc"]).reset_index(drop=True)
in_train = r.timestamp_utc < pd.Timestamp("2025-07-01")
med_D_tr = r.ba.map(r[in_train].groupby("ba").D.median())
med_DF_tr = r.ba.map(r[in_train].groupby("ba").DF.median())
med_D_all = r.groupby("ba").D.transform("median")
med_DF_all = r.groupby("ba").DF.transform("median")
rule = lambda x, m: (x <= 0) | (x > 3 * m) | (x < 0.2 * m)
diff = pd.Series({
    "step 1 (demand)": int((rule(r.D, med_D_all) != rule(r.D, med_D_tr)).sum()),
    "step 2 (forecast)": int((rule(r.DF, med_DF_all) != rule(r.DF, med_DF_tr)).sum()),
    "step 5 (interchange)": int(((r.TI.abs() > 3 * med_D_all) != (r.TI.abs() > 3 * med_D_tr)).sum()),
}, name="values flagged differently with train-only medians")
print(diff.to_string())
print("largest relative change in a BA median (all months vs train only): "
      f"{((r.groupby('ba').D.median() / r[in_train].groupby('ba').D.median()) - 1).abs().max() * 100:.2f}%")

# %% [markdown]
# **What this shows:** With medians from the training months only, just 1 value is flagged differently (one demand value in step 1) out of about a million checked, and no forecast or interchange values. The BA medians move by at most 6.75%, far too little to matter for a rule that only fires at 3 times or 0.2 times the median. So using all 24 months for the cleaning medians leaks nothing useful into the test score.

# %% [markdown]
# **Missing values.** Short gaps of 3 hours or less are filled by linear interpolation inside each BA. Longer gaps are not filled, because a straight line over many hours would invent a demand curve. Rows where demand or forecast is still missing after this are flagged as `long_gap` and dropped before modeling (the target needs both). We drop them only after building the lag features, so the hourly grid stays regular.

# %%
def fill_short_gaps(s, max_len=3):
    """Interpolate runs of at most max_len missing hours; leave longer runs missing."""
    na = s.isna()
    run_len = na.groupby((na != na.shift()).cumsum()).transform("size")
    return s.where(~(na & (run_len <= max_len)), s.interpolate(limit_area="inside"))

missing_before = df[VALUE_COLS].isna()
for c in VALUE_COLS:
    df[c] = df.groupby("ba")[c].transform(fill_short_gaps)
filled = (missing_before & df[VALUE_COLS].notna()).sum()
still_missing = df[VALUE_COLS].isna().sum()
print(pd.DataFrame({"filled by interpolation": filled, "still missing (long gaps)": still_missing}).T.to_string())

df["long_gap"] = df.D.isna() | df.DF.isna()
print(f"\nrows flagged long_gap (D or DF missing): {df.long_gap.sum():,} of {len(df):,} "
      f"({df.long_gap.mean() * 100:.2f}%)")
print("flagged rows per BA:", df[df.long_gap].groupby("ba").size().to_dict())

print("\nTVA around 2024-01-21 06:00 UTC, after cleaning")
display(df.loc[tva_window, ["ba", "timestamp_utc", "D", "DF", "NG", "TI"]])

# Interpolation uses the value after a gap, so check how many filled D / DF values fall in the
# validation and test months (these could feed the label of that hour).
late = df.timestamp_utc >= pd.Timestamp("2025-07-01")
filled_DD = (missing_before[["D", "DF"]] & df[["D", "DF"]].notna()).any(axis=1)
print(f"\nhours with an interpolated D or DF: {filled_DD.sum()} in total, "
      f"{(filled_DD & late).sum()} in the validation and test months (of {late.sum():,} hours there)")

# %% [markdown]
# **What this shows:** Interpolation fills a gap from the hours on both sides, so a filled value has seen a little of the future. Only 73 hours have an interpolated demand or forecast, and 25 of them are in the validation and test months (out of 88,320 hours there). The lag features use data from 24 hours back or older, so an interpolated value only reaches a feature through hours that were already in the past. The effect on any score is negligible.

# %% [markdown]
# ### 1.4 Local time and calendar
# EIA stores time in UTC. Demand follows local clocks (people wake up at 7 am local time), so we convert each BA to its own time zone and build the calendar columns from local time. Holidays are the US federal holidays from pandas.

# %%
TZ = {"PJM": "America/New_York", "NYIS": "America/New_York", "ISNE": "America/New_York",
      "FPL": "America/New_York", "FPC": "America/New_York", "DUK": "America/New_York",
      "CPLE": "America/New_York", "LGEE": "America/New_York",
      "MISO": "America/Chicago", "ERCO": "America/Chicago", "SWPP": "America/Chicago",
      "SOCO": "America/Chicago", "TVA": "America/Chicago",
      "PACE": "America/Denver", "PSCO": "America/Denver",
      "AZPS": "America/Phoenix", "SRP": "America/Phoenix",
      "CISO": "America/Los_Angeles", "BPAT": "America/Los_Angeles", "NEVP": "America/Los_Angeles"}
df["local_time"] = pd.concat([
    g.timestamp_utc.dt.tz_localize("UTC").dt.tz_convert(TZ[ba]).dt.tz_localize(None)
    for ba, g in df.groupby("ba")])
df["hour"] = df.local_time.dt.hour
df["dow"] = df.local_time.dt.day_of_week         # 0 = Monday
df["month"] = df.local_time.dt.month
holidays = USFederalHolidayCalendar().holidays("2023-12-01", "2026-01-31")
df["holiday"] = df.local_time.dt.normalize().isin(holidays).astype(int)
print("holiday hours:", df.holiday.sum(), " BAs per time zone:", pd.Series(TZ).value_counts().to_dict())

# %% [markdown]
# ### 1.5 Appendix: how the compact file was made
# This is the script we used on the full EBA.zip. It reads the large text file one line at a time (one line is one series), keeps only the series listed in 1.1, and pivots them to one row per BA and hour. It only runs if `EBA.zip` is next to the notebook, so the notebook still works without the big download.

# %%
def build_compact_file(zip_path="EBA.zip", out="eba_hourly_wide.csv.gz"):
    import json, re, zipfile
    bas = sorted(TZ)
    fuels = ["SUN", "WND", "WAT", "NUC", "NG", "COL", "OTH"]
    mwh = re.compile(rf"^EBA\.({'|'.join(bas)})-ALL\.(D|DF|TI|NG)(?:\.({'|'.join(fuels)}))?\.H$")
    co2 = re.compile(rf"^EBA\.({'|'.join(bas)})\.CO2\.EM\.([A-Z]+)\.H$")
    rows = []
    with zipfile.ZipFile(zip_path) as z, z.open("EBA.txt") as f:
        for line in f:                                   # never loads the whole file
            s = json.loads(line)
            sid = s.get("series_id", "")
            if m := mwh.match(sid):
                col = f"NG_{m[3]}" if m[3] else m[2]
            elif m := co2.match(sid):
                col = f"CO2_{m[2]}"
            else:
                continue
            rows += [(m[1], t, col, None if v is None else float(v))
                     for t, v in s["data"] if "20240101T00" <= t <= "20251231T23"]
    long = pd.DataFrame(rows, columns=["ba", "timestamp_utc", "col", "value"])
    long["timestamp_utc"] = pd.to_datetime(long.timestamp_utc, format="%Y%m%dT%H")
    wide = long.pivot_table(index=["ba", "timestamp_utc"], columns="col", values="value", aggfunc="first")
    grid = pd.MultiIndex.from_product([bas, pd.date_range("2024-01-01", "2025-12-31 23:00", freq="h")])
    wide = wide.reindex(grid)
    co2_cols = wide.filter(like="CO2_")                  # no CO2 total series exists, so add the fuels
    has = co2_cols.notna().groupby(level=0).transform("any")
    wide["CO2_EM"] = co2_cols.fillna(0).sum(axis=1).where(~(co2_cols.isna() & has).any(axis=1) & has.any(axis=1))
    cols = ["D", "DF", "NG", "TI"] + [f"NG_{f}" for f in fuels] + ["CO2_EM"]
    wide.reindex(columns=cols).rename_axis(["ba", "timestamp_utc"]).reset_index().to_csv(
        out, index=False, float_format="%.0f", compression="gzip", date_format="%Y-%m-%dT%H")

if os.path.exists("EBA.zip"):
    build_compact_file()
else:
    print("EBA.zip not found, using the compact file that is already there.")

# %% [markdown]
# ## 2. Goal and success metric
# **Question:** at the time the day-ahead forecast is published, will a given hour turn out to be a *grid stress hour*?
#
# **Stress hour:** actual demand is above the BA's own forecast by more than that BA's usual worst error. In numbers, the forecast error is
#
# $$e_t = \frac{D_t - DF_t}{DF_t}$$
#
# and hour $t$ is a stress hour when $e_t$ is above the 97th percentile of that BA's errors in the training period (January 2024 to June 2025). Only under-forecasting counts. Over-forecasting wastes some money, but under-forecasting is the dangerous side: the operator has to buy power at short notice, call on reserves, or in the worst case shed load.
#
# **Why a threshold per BA.** Some BAs have a forecast that is always low. For FPC the median error is about +30%, so a single cutoff like "more than 5% above forecast" would mark almost every FPC hour as stress and almost no MISO hour. A per-BA cutoff asks a fairer question: is this hour unusual *for this operator*. The cutoffs use the training months only, so nothing from validation or test leaks into the label.
#
# **Why it matters.** If an operator knows a day ahead that some hours are likely to be under-forecast, it can hold more reserves for those hours, line up extra supply, or warn neighbours, which is cheaper and safer than reacting in real time.
#
# **Success metric.** Stress hours are rare (about 3% by design), so accuracy is useless: a model that always says "no stress" is about 97% accurate. We use:
# - **PR-AUC (average precision), primary.** It only looks at how well the model ranks the rare positive hours, and its no-skill value equals the share of positives.
# - **Recall at fixed precision.** Out of all real stress hours, how many do we catch when we only accept alerts that are right at least a set share of the time. This matches how an operator would use the alerts.
# - **ROC-AUC, secondary.** Common and easy to compare, but it looks good on rare classes even when precision is poor, so it is not the main number.

# %%
TRAIN_END, VAL_END = pd.Timestamp("2025-07-01"), pd.Timestamp("2025-10-01")
df["split"] = np.select([df.timestamp_utc < TRAIN_END, df.timestamp_utc < VAL_END], ["train", "val"], "test")
df["err"] = (df.D - df.DF) / df.DF
thr = df[df.split == "train"].groupby("ba")["err"].quantile(0.97).rename("thr")
df = df.join(thr, on="ba")
df["err_rel"] = df.err / df.thr                       # 1.0 is the stress line for every BA
df["stress"] = (df.err > df.thr).astype(float).where(df.err.notna())

print("stress cutoff per BA (% above forecast):")
print((thr * 100).round(2).sort_values().to_string())
summary = df[df.stress.notna()].groupby("split").stress.agg(hours="size", stress_hours="sum", share="mean")
summary["share"] = (summary.share * 100).round(2)
summary.loc[["train", "val", "test"]]

# %%
fig, ax = plt.subplots(figsize=(11, 4.5))
t = (thr * 100).sort_values()
ax.bar(t.index, t.values, color=PALETTE[0])
ax.set_title("Stress cutoff per BA (97th percentile of training forecast error)")
ax.set_xlabel("Balancing authority")
ax.set_ylabel("Demand above forecast (%)")
ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
plt.show()

# %% [markdown]
# **What this shows:** The cutoffs are very different between BAs. MISO only needs demand 2.60% above its forecast to count as stress, while FPC needs 42.53%. The BAs on the right (LGEE, PSCO, AZPS, NEVP, CISO, FPC) have forecasts that are often far below real demand, so their normal error is already large. This is why one shared cutoff would not work.
#
# With these cutoffs, 3.00% of training hours are stress hours, 1.82% of validation hours and 3.67% of test hours. So the label is not fully stable over time: the summer validation months were calmer than the training period and the autumn test months were rougher.

# %% [markdown]
# ## 3. Exploratory data analysis
# All EDA from 3.3 onward uses the **training period only** (January 2024 to June 2025). The validation and test months are kept unseen, so nothing we learn by looking at plots can leak into the final score. Sections 3.1 and 3.2 look at data quality over the whole file, since that is what the cleaning in 1.3 was based on.
#
# ### 3.1 Outliers

# %%
order = sorted(df.ba.unique())
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for ax, data, title in [(axes[0], raw, "Before cleaning"), (axes[1], df, "After cleaning")]:
    ratio = data.D / data.groupby("ba").D.transform("median")
    ax.boxplot([ratio[data.ba == b].dropna() for b in order], flierprops=dict(markersize=2, alpha=0.4))
    ax.set_xticks(range(1, len(order) + 1), order, rotation=60)
    ax.set_title(f"Demand relative to BA median, {title.lower()}")
    ax.set_xlabel("Balancing authority")
    ax.set_ylabel("Demand / BA median demand (ratio)")
axes[0].set_yscale("symlog", linthresh=1)
plt.tight_layout()
plt.show()

# %% [markdown]
# **What this shows:** Before cleaning (left, log scale) a few points sit far away from everything else. TVA has one hour near 10 million MWh (the max in the `describe` table) and a few negative hours, and several BAs report hours with zero demand. These are reporting errors, not real demand. After the cleaning in 1.3 (right), every BA stays below 3 times its median. The dots above the whiskers are now real peak hours on hot or cold days, so we kept them.

# %%
def outlier_counts(s):
    s = s.dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    z = (s - s.mean()) / s.std()
    return pd.Series({"hours": len(s),
                      "IQR outliers": int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()),
                      "|z| > 3": int((z.abs() > 3).sum()),
                      "max error %": round(s.max() * 100, 1), "min error %": round(s.min() * 100, 1)})

outlier_table = df.groupby("ba").err.apply(outlier_counts).unstack()
outlier_table.loc["ALL (pooled)"] = outlier_counts(df.err)
outlier_table

# %%
fig, ax = plt.subplots(figsize=(14, 5))
ax.boxplot([df.loc[df.ba == b, "err"].dropna() * 100 for b in order], showfliers=False)
ax.scatter(range(1, len(order) + 1), thr[order] * 100, color=PALETTE[1], zorder=3, label="stress cutoff (train 97th pct)")
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xticks(range(1, len(order) + 1), order, rotation=60)
ax.set_title("Forecast error per BA (boxes: 25th to 75th pct, whiskers: 1.5 IQR, fliers hidden)")
ax.set_xlabel("Balancing authority")
ax.set_ylabel("(Demand - forecast) / forecast (%)")
ax.legend(loc="upper left")
plt.tight_layout()
plt.show()

# %% [markdown]
# **What this shows:** Most BAs have a median error close to 0, which is what a good forecast looks like. A few do not. FPC's whole box sits around +30%, and LGEE, NEVP, PSCO and CISO also lean above zero, so their forecasts are low most of the time. The orange dots show that each cutoff sits near the top of that BA's own spread.
#
# The table above flags many hours as outliers: 32,859 by the IQR rule and 11,493 by |z| > 3 when all BAs are pooled. SOCO alone has 3,521 IQR outliers because its box is very narrow. We did **not** remove these. A large forecast miss is exactly the event we want to predict, so deleting it would delete the target. Only the impossible values from 1.3 were removed, and after that the largest error left is 94.0% (AZPS).

# %% [markdown]
# ### 3.2 Missing values

# %%
miss = raw.drop(columns="timestamp_utc").groupby("ba").agg(lambda c: c.isna().mean() * 100)
fig, ax = plt.subplots(figsize=(13, 8))
im = ax.imshow(miss.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(miss.shape[1]), miss.columns, rotation=45, ha="right")
ax.set_yticks(range(miss.shape[0]), miss.index)
for i in range(miss.shape[0]):
    for j in range(miss.shape[1]):
        v = miss.values[i, j]
        ax.text(j, i, f"{v:.0f}" if v >= 1 else (f"{v:.1f}" if v > 0 else ""), ha="center", va="center",
                fontsize=8, color="white" if v > 60 else "black")
ax.set_title("Missing values in the raw file (% of hours, per BA and column)")
ax.set_xlabel("Column")
ax.set_ylabel("Balancing authority")
ax.grid(False)
fig.colorbar(im, ax=ax, label="Missing (% of hours)")
plt.tight_layout()
plt.show()

# %% [markdown]
# **What this shows:** Demand, forecast and generation are almost complete. No BA misses more than about 2% of any of them. The dark blocks are fuels a BA does not report at all, for example wind for CPLE, DUK, FPC, FPL and LGEE, or nuclear for PACE and PSCO. Those were set to 0 because the BA has no such plants. A few partial gaps are real (NG_OTH for SRP and PSCO, NG_COL for ISNE, NG_WAT for SOCO). They stay missing and are filled with the training median inside the model pipelines. CO2_EM is 72% to 88% empty for every BA, which is why we dropped it.

# %% [markdown]
# ### 3.3 Distributions
# From here on, EDA uses the training period only.

# %%
tr = df[(df.split == "train") & ~df.long_gap].copy()
tr["D_rel"] = tr.D / tr.groupby("ba").D.transform("median")
tr["ren_share"] = (tr.NG_SUN + tr.NG_WND + tr.NG_WAT) / tr.NG
tr["net_import"] = -tr.TI / tr.D

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
axes[0].hist(tr.D_rel, bins=80, color=PALETTE[0])
axes[0].set_title("Demand relative to BA median")
axes[0].set_xlabel("Demand / BA median demand (ratio)")
axes[0].set_ylabel("Number of hours")
e = (tr.err * 100).clip(-30, 60)
axes[1].hist(e[tr.stress == 0], bins=90, color=PALETTE[0], label="normal hour")
axes[1].hist(e[tr.stress == 1], bins=90, color=PALETTE[1], label="stress hour")
axes[1].set_title("Forecast error (clipped to -30% .. 60%)")
axes[1].set_xlabel("(Demand - forecast) / forecast (%)")
axes[1].set_ylabel("Number of hours")
axes[1].legend()
axes[2].hist(tr.ren_share.clip(0, 1) * 100, bins=50, color=PALETTE[2])
axes[2].set_title("Renewable share of generation")
axes[2].set_xlabel("Solar + wind + hydro / net generation (%)")
axes[2].set_ylabel("Number of hours")
plt.tight_layout()
plt.show()
print(tr[["D_rel", "err", "ren_share", "net_import"]].describe().round(3).to_string())

# %% [markdown]
# **What this shows:** Demand is skewed to the right. Most hours are near the BA median, and a long tail goes up to 2.415 times the median during hot or cold spells. The forecast error is centred just above zero (median 0.012, mean 0.032 as a fraction), so on average forecasts are a little low. There is a second bump around +30%, which is FPC's biased forecast. Stress hours (orange) sit at the right edge of each BA's own error range, which is why they are spread out instead of starting at one fixed value.
#
# Renewable share is often close to 0 (BAs with little wind, solar or hydro) and has a median of 0.156. Some raw values are above 1 (max 3.828) because net generation can be very small in some hours, so the plot clips the share to 0 to 100%.

# %% [markdown]
# ### 3.4 Hourly, weekly and seasonal profiles

# %%
SHOW = ["PJM", "ERCO", "CISO", "FPL", "BPAT"]
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
for b, c in zip(SHOW, PALETTE):
    s = tr[tr.ba == b]
    axes[0].plot(s.groupby("hour").D_rel.mean(), color=c, marker="o", markersize=3, label=b)
    axes[1].plot(s.groupby("month").D_rel.mean(), color=c, marker="o", markersize=3, label=b)
axes[0].set_title("Average demand by local hour")
axes[0].set_xlabel("Local hour of day")
axes[0].set_xticks(range(0, 24, 3))
axes[1].set_title("Average demand by month")
axes[1].set_xlabel("Month")
axes[1].set_xticks(range(1, 13))
for ax in axes:
    ax.set_ylabel("Demand / BA median demand (ratio)")
    ax.legend(title="BA", ncol=2)
plt.tight_layout()
plt.show()

# %% [markdown]
# **What this shows:** Each BA has the usual daily shape: low at night and high in the afternoon or evening. FPL swings the most within a day and BPAT the least. CISO has a dip around midday, which fits the large amount of solar in California. The monthly plot shows two kinds of BA. The southern ones (FPL, ERCO, CISO) peak in July and August because of air conditioning, while BPAT in the Pacific Northwest peaks in winter because of electric heating. PJM has both a summer and a winter peak. So hour and month matter, but in different ways for different BAs, and the model also needs the BA itself as a feature.

# %%
def rate_heatmap(col, labels, title, xlabel, figsize):
    rate = tr.pivot_table(index="ba", columns=col, values="stress", aggfunc="mean") * 100
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(rate.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(rate.shape[1]), labels)
    ax.set_yticks(range(rate.shape[0]), rate.index)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Balancing authority")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Stress hours (% of hours)")
    plt.tight_layout()
    plt.show()
    top = rate.stack().sort_values(ascending=False).head(5).round(1)
    print(f"highest cells (BA, {col}, % stress hours):", top.to_dict())
    print(f"BAs with no {col} above 6% stress:", [b for b in rate.index if rate.loc[b].max() <= 6])
    return rate

rate_hour = rate_heatmap("hour", range(24), "Share of stress hours by local hour and BA (training period)",
                         "Local hour of day", (14, 7))

# %% [markdown]
# **What this shows:** Stress hours are not spread evenly over the day, and the pattern is different for each BA. CISO has the strongest pattern: 20.8% of its 13:00 hours and 18.4% of its 12:00 hours are stress hours. That is the middle of the day, when solar output is highest, so our guess is that the forecast struggles with solar, but EIA-930 cannot confirm this. FPL (17.8% at midnight) and PJM have their stress hours at night, and SOCO around 4:00 (17.2%). Eight BAs (CPLE, DUK, ERCO, FPC, LGEE, MISO, SRP, SWPP) never go above 6% in any hour, so for them the hour of day says little. Trees can learn this kind of BA-by-hour combination, a straight-line model cannot.

# %%
rate_month = rate_heatmap("month", range(1, 13), "Share of stress hours by month and BA (training period)",
                          "Month", (11, 7))

# %% [markdown]
# **What this shows:** Seasons matter too, but again per BA. The highest cells are AZPS in February (14.2%), FPC in January (12.0%), SOCO in September (11.9%) and August (11.6%), and PJM in June (11.6%). These look like single weather events, such as a cold snap or a heat wave, more than a fixed seasonal rule. January to June appear twice in the training period and July to December only once, so one bad week in one year can make a whole month look risky. BPAT, CPLE, DUK and SRP stay at or below 6% in every month.

# %%
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
by_dow = tr.groupby("dow").stress.mean() * 100
axes[0].bar(DAYS, by_dow.values, color=PALETTE[0])
axes[0].set_title("Stress hours by day of week")
axes[0].set_xlabel("Day of week (local)")
axes[0].set_ylabel("Stress hours (% of hours)")
by_hol = tr.groupby("holiday").stress.mean() * 100
axes[1].bar(["normal day", "federal holiday"], by_hol.values, color=[PALETTE[0], PALETTE[1]])
axes[1].set_title("Stress hours on holidays")
axes[1].set_xlabel("Day type")
axes[1].set_ylabel("Stress hours (% of hours)")
plt.tight_layout()
plt.show()
print("stress % by day:", by_dow.round(2).to_dict())
print("stress % normal vs holiday:", by_hol.round(2).to_dict(), " holiday hours:", int(tr.holiday.sum()))

# %% [markdown]
# **What this shows:** Sunday has the most stress hours (4.18%) and Thursday the fewest (2.58%). Federal holidays have 3.96% against 2.97% on normal days. A likely reason is that weekend and holiday demand is less regular, so it is harder to forecast. The differences are small, though, and holidays are only 7,676 training hours, so we expect these features to help a little at most.

# %% [markdown]
# ### 3.5 Relationships with the forecast error
# There is no weather data in EIA-930, so we cannot plot demand against temperature. Instead we look at how the error moves with hour, month, renewable share and interchange. To compare BAs on one scale we use the *relative error* `err / cutoff`, so the value 1 is the stress line for every BA.

# %%
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
for ax, col, xlabel in [(axes[0, 0], "hour", "Local hour of day"), (axes[0, 1], "month", "Month")]:
    q = tr.groupby(col).err_rel.quantile([0.1, 0.5, 0.9]).unstack()
    ax.fill_between(q.index, q[0.1], q[0.9], color=PALETTE[0], alpha=0.25, label="10th to 90th pct")
    ax.plot(q.index, q[0.5], color=PALETTE[0], marker="o", markersize=3, label="median")
    ax.axhline(1, color=PALETTE[1], linestyle="dashed", label="stress line")
    ax.set_title(f"Relative forecast error by {col}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Error / BA cutoff (ratio)")
    ax.set_ylim(q[0.1].min() - 0.1, 1.45)
    ax.legend(loc="upper center", ncol=3)
for ax, col, xlabel in [(axes[1, 0], "ren_share", "Renewable share of generation (ratio)"),
                        (axes[1, 1], "net_import", "Net imports / demand (ratio)")]:
    d = tr[[col, "err_rel"]].dropna()
    d = d[d[col].between(d[col].quantile(0.005), d[col].quantile(0.995))]
    hb = ax.hexbin(d[col], d.err_rel.clip(-4, 4), gridsize=50, bins="log", cmap="Blues", mincnt=1)
    ax.axhline(1, color=PALETTE[1], linestyle="dashed", label="stress line")
    r = d[col].corr(d.err_rel, method="spearman")
    ax.set_title(f"Relative error vs {xlabel.split(' (')[0].lower()} (Spearman r = {r:.2f})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Error / BA cutoff (ratio, clipped to -4 .. 4)")
    ax.legend(loc="lower right")
    fig.colorbar(hb, ax=ax, label="Hours (log scale)")
plt.tight_layout()
plt.show()

# %% [markdown]
# **What this shows:** The median relative error moves a little with the hour of day (lowest around 7:00 and 18:00) and hardly at all with the month. The 10th to 90th percentile band stays under the stress line at every hour and every month. When all BAs are pooled, stress hours are not tied to one time of day or one season.
#
# Renewable share has almost no link to the error (Spearman r = -0.09). Net imports have a weak link (r = 0.15): when a BA imports more of its power, real demand tends to come in a bit above the forecast. Neither one separates stress hours on its own, so the model has to combine several weak signals.

# %% [markdown]
# ### 3.6 Feature engineering and leakage check
# The model predicts hour $t$ at the time the day-ahead forecast is published. At that moment the forecast $DF_t$ for every hour of the next day is known, but no actual value for day $t$ is. To be safe, **every feature built from actual data (demand, generation, interchange, past errors) uses hours $t-24$ or older.** The only things from hour $t$ are the forecast and the calendar.
#
# Features:
# - **Calendar:** hour of day as sine and cosine (so 23:00 and 00:00 are close), day of week, weekend flag, federal holiday flag, month as sine and cosine.
# - **Forecast:** forecast level relative to the BA median, forecast ramp from the previous hour, forecast compared with actual demand 24 h and 168 h (one week) earlier.
# - **Lagged demand:** demand 24 h and 168 h earlier, relative to the BA median.
# - **Rolling forecast error:** the relative error 24 h and 168 h earlier, and the mean and spread of the relative error over the 24 h and 168 h windows that end at $t-24$.
# - **Grid mix:** renewable share and net import ratio 24 h earlier.
# - **BA:** the balancing authority itself, as a category.
#
# Scales like the BA median come from training data only.

# %%
D_scale = df.ba.map(df[df.split == "train"].groupby("ba").D.median())
g = df.groupby("ba")
lag = lambda col, k: g[col].shift(k)
roll = lambda col, w, how: g[col].transform(lambda s: s.shift(24).rolling(w, min_periods=w // 2).agg(how))

df["ren_share"] = (df.NG_SUN + df.NG_WND + df.NG_WAT) / df.NG
df["net_import"] = -df.TI / df.D

feat = pd.DataFrame(index=df.index)
feat["hour_sin"] = np.sin(2 * np.pi * df.hour / 24)
feat["hour_cos"] = np.cos(2 * np.pi * df.hour / 24)
feat["dow"] = df.dow
feat["weekend"] = (df.dow >= 5).astype(int)
feat["holiday"] = df.holiday
feat["month_sin"] = np.sin(2 * np.pi * df.month / 12)
feat["month_cos"] = np.cos(2 * np.pi * df.month / 12)
feat["DF_level"] = df.DF / D_scale
feat["DF_ramp"] = (df.DF - lag("DF", 1)) / df.DF
feat["DF_vs_lag24"] = df.DF / lag("D", 24) - 1
feat["DF_vs_lag168"] = df.DF / lag("D", 168) - 1
feat["D_lag24"] = lag("D", 24) / D_scale
feat["D_lag168"] = lag("D", 168) / D_scale
feat["err_lag24"] = lag("err_rel", 24)
feat["err_lag168"] = lag("err_rel", 168)
feat["err_roll24_mean"] = roll("err_rel", 24, "mean")
feat["err_roll168_mean"] = roll("err_rel", 168, "mean")
feat["err_roll168_std"] = roll("err_rel", 168, "std")
feat["ren_share_lag24"] = lag("ren_share", 24).clip(0, 1)
feat["net_import_lag24"] = lag("net_import", 24)
FEATURES_ALL = list(feat.columns)
df = pd.concat([df, feat.drop(columns=["dow", "holiday"])], axis=1)   # these two are already in df

leak = pd.DataFrame([
    ("hour_sin, hour_cos, dow, weekend, holiday, month_sin, month_cos", "calendar of hour t", "known in advance"),
    ("DF_level", "DF at t", "t (the forecast itself, published day ahead)"),
    ("DF_ramp", "DF at t and t-1", "t (forecasts only)"),
    ("DF_vs_lag24", "DF at t, D at t-24", "t-24 for actuals"),
    ("DF_vs_lag168", "DF at t, D at t-168", "t-168 for actuals"),
    ("D_lag24, D_lag168", "D at t-24, t-168", "t-24"),
    ("err_lag24, err_lag168", "D and DF at t-24, t-168", "t-24"),
    ("err_roll24_mean", "errors t-47 .. t-24", "t-24"),
    ("err_roll168_mean, err_roll168_std", "errors t-191 .. t-24", "t-24"),
    ("ren_share_lag24", "NG by fuel at t-24", "t-24"),
    ("net_import_lag24", "TI and D at t-24", "t-24"),
    ("ba", "which BA", "known in advance"),
    ("target: stress", "D and DF at t", "t (only used as the label)"),
], columns=["feature", "built from", "latest data used"])
leak

# %% [markdown]
# A quick automatic check: if any feature secretly used hour $t$ demand, it would be almost perfectly correlated with the error at $t$. The largest correlation below should be far from 1.

# %%
check = df.loc[(df.split == "train") & ~df.long_gap, FEATURES_ALL + ["err_rel"]].corr()["err_rel"].drop("err_rel")
print("largest |correlation| between a feature and the hour-t error:",
      check.abs().idxmax(), round(check.abs().max(), 3))

# Part of that correlation only says that some BAs are always biased. Remove each BA's mean and look again.
t_ = df[(df.split == "train") & ~df.long_gap][["ba", "err_rel", "err_lag24"]].dropna()
within = (t_.err_rel - t_.groupby("ba").err_rel.transform("mean")).corr(
          t_.err_lag24 - t_.groupby("ba").err_lag24.transform("mean"))
print("err_lag24 vs hour-t error: pooled", round(t_.err_rel.corr(t_.err_lag24), 3), "| within BA (BA means removed)", round(within, 3))

# %% [markdown]
# **What this shows:** The highest correlation is err_lag24 at 0.611. That is not leakage. err_lag24 is built from demand and forecast 24 hours earlier, which are known at forecast time. It is high because forecast errors repeat from one day to the next. Part of it only reflects that some BAs are biased all the time: with each BA's mean removed, the correlation drops to 0.463, which is still a real day-to-day pattern.
#
# A correlation check like this cannot prove there is no leakage. The real argument is the availability table above: every feature uses only the forecast and the calendar for hour $t$, and actual data from $t-24$ or earlier.

# %% [markdown]
# ### 3.7 Correlation between features

# %%
tr = df[(df.split == "train") & ~df.long_gap]
corr = tr[FEATURES_ALL + ["stress"]].corr()
fig, ax = plt.subplots(figsize=(13, 11))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right")
ax.set_yticks(range(len(corr)), corr.index)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.values[i, j]:.1f}", ha="center", va="center", fontsize=7,
                color="white" if abs(corr.values[i, j]) > 0.6 else "black")
ax.set_title("Pearson correlation between features and the stress label (training period)")
ax.grid(False)
fig.colorbar(im, ax=ax, label="Correlation coefficient", shrink=0.8)
plt.tight_layout()
plt.show()

# %% [markdown]
# **What this shows:** Most features are only weakly correlated with each other. The strong pairs make sense: forecast level and demand 24 h earlier (both describe how high demand is), day of week and weekend, and the rolling errors with each other. The bottom row shows that no single feature has a strong straight-line link with the stress label. The largest is err_lag24 at about 0.2. So we expect a linear model to struggle and tree models to do better.

# %% [markdown]
# ### 3.8 Feature importance against the target
# Mutual information measures how much knowing a feature reduces the uncertainty about the label. Unlike correlation, it also picks up relationships that are not straight lines. We use a random sample of 60,000 training hours to keep it fast.

# %%
sample = tr.sample(60_000, random_state=SEED)
Xs = sample[FEATURES_ALL].fillna(sample[FEATURES_ALL].median())
discrete = [c in ("dow", "weekend", "holiday") for c in FEATURES_ALL]
mi = pd.Series(mutual_info_classif(Xs, sample.stress, discrete_features=discrete, random_state=SEED),
               index=FEATURES_ALL).sort_values()
fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(mi.index, mi.values, color=PALETTE[0])
ax.set_title("Mutual information between each feature and the stress label")
ax.set_xlabel("Mutual information (nats)")
ax.set_ylabel("Feature")
plt.tight_layout()
plt.show()
print(mi.sort_values(ascending=False).round(4).to_string())

# %% [markdown]
# **What this shows:** The relative error at the same hour yesterday (err_lag24, 0.0210) carries by far the most information, more than twice the next one, the error one week ago (err_lag168, 0.0091). Then come the forecast compared with yesterday's demand (DF_vs_lag24, 0.0059) and the rolling error features. So forecast errors repeat: if a BA under-forecast at this hour yesterday, it often does it again today. The calendar flags (day of week, weekend, holiday) carry almost nothing (holiday 0.0000), and neither does demand a week ago (D_lag168, 0.0000). Month is different: month_sin (0.0037) is about as informative as the rolling error features (0.0038 each).

# %% [markdown]
# ### 3.9 PCA
# PCA finds the directions of largest spread in the (scaled) features. If stress hours sat in their own corner of feature space, they would show up as a separate cloud in the first two components.

# %%
pca_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("pca", PCA(random_state=SEED))])
pcs = pca_pipe.fit_transform(sample[FEATURES_ALL])
pca = pca_pipe.named_steps["pca"]
ev = pca.explained_variance_ratio_

fig, ax = plt.subplots(figsize=(10, 4.5))
k = np.arange(1, len(ev) + 1)
ax.bar(k, ev * 100, color=PALETTE[0], label="each component")
ax.plot(k, np.cumsum(ev) * 100, color=PALETTE[1], marker="o", markersize=4, label="cumulative")
ax.set_title("PCA scree plot (training sample)")
ax.set_xlabel("Principal component")
ax.set_ylabel("Variance explained (%)")
ax.set_xticks(k)
ax.legend(loc="center right")
plt.tight_layout()
plt.show()
print("components needed for 80% / 90% of variance:", int(np.searchsorted(np.cumsum(ev), 0.8) + 1),
      "/", int(np.searchsorted(np.cumsum(ev), 0.9) + 1))
print("PC1 and PC2 explain", round(ev[:2].sum() * 100, 1), "% together")

# %% [markdown]
# **What this shows:** No single component explains much. The first two together explain 34.3% of the variance, and it takes 10 components to reach 80% and 13 to reach 90%. The features are not very redundant, which agrees with the correlation heatmap.

# %%
y_s = sample.stress.values
fig, ax = plt.subplots(figsize=(9, 7))
ax.scatter(pcs[y_s == 0, 0], pcs[y_s == 0, 1], s=3, alpha=0.15, color=PALETTE[0], label="normal hour")
ax.scatter(pcs[y_s == 1, 0], pcs[y_s == 1, 1], s=6, alpha=0.6, color=PALETTE[1], label="stress hour")
ax.set_title("Training sample projected on the first two principal components")
ax.set_xlabel(f"PC1 ({ev[0] * 100:.1f}% of variance)")
ax.set_ylabel(f"PC2 ({ev[1] * 100:.1f}% of variance)")
ax.legend(markerscale=3)
plt.tight_layout()
plt.show()

# %% [markdown]
# **What this shows:** Stress hours (orange) do not form their own cloud. They lean to the right (higher PC1) but overlap heavily with normal hours. So there is no simple linear cut in the two main directions that separates the classes. This is also why we do not feed PCA components into the models: PCA keeps the directions with the most spread, and the small signals that predict stress would get lost.

# %%
load = pd.DataFrame(pca.components_[:2].T, index=FEATURES_ALL, columns=["PC1", "PC2"])
fig, ax = plt.subplots(figsize=(10, 8))
y = np.arange(len(load))
ax.barh(y - 0.2, load.PC1, height=0.4, color=PALETTE[0], label="PC1")
ax.barh(y + 0.2, load.PC2, height=0.4, color=PALETTE[1], label="PC2")
ax.set_yticks(y, load.index)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_title("PCA loadings of each feature on PC1 and PC2")
ax.set_xlabel("Loading (weight in the component)")
ax.set_ylabel("Feature")
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# **What this shows:** PC1 is mostly the error history. The lagged and rolling errors load positive, and the forecast compared with lagged demand loads negative. A high PC1 means the BA has been under-forecasting lately, which is why stress hours lean to the right in the scatter plot. PC2 is mostly the demand level (forecast level, demand 24 h and 168 h earlier) together with time of day and time of year. Demand level is the biggest source of spread in the data, but it is not what drives stress.

# %% [markdown]
# ### 3.10 Feature selection
# Two features with a correlation above 0.9 carry almost the same information. For each such pair we keep the one with higher mutual information and drop the other. Features with mutual information of practically zero are kept for now: the tree models can still use them in combination, and permutation importance in section 5 checks them again on the test set.
#
# A second check drops features based on how much the model uses them. That needs a trained model, so it comes in section 4.7, where the choice is made on the validation months only. Its test scores are only looked at in section 5.7, after the test set has been opened.

# %%
upper = corr.loc[FEATURES_ALL, FEATURES_ALL].where(np.triu(np.ones((len(FEATURES_ALL),) * 2, dtype=bool), k=1))
print("most correlated feature pairs:")
print(upper.stack().abs().sort_values(ascending=False).head(5).round(3).to_string(), "\n")
pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(FEATURES_ALL) for b in FEATURES_ALL[i + 1:]
         if abs(corr.loc[a, b]) > 0.9]
drop = {b if mi[a] >= mi[b] else a for a, b, _ in pairs}
for a, b, r in pairs:
    print(f"{a} vs {b}: r = {r:.2f}  ->  drop {b if mi[a] >= mi[b] else a}")
FEATURES = [f for f in FEATURES_ALL if f not in drop]
print(f"\nkept {len(FEATURES)} of {len(FEATURES_ALL)} features:", FEATURES)

# %% [markdown]
# **What this shows:** No pair goes above 0.9. The closest is forecast level against demand 24 h earlier (0.896), so this filter removes nothing and all 20 features stay. That is a result, not a skipped step: the features are not redundant enough to drop on correlation alone, which agrees with the PCA scree plot (10 components for 80% of the variance). The selection that actually tests features against the target is the model-based drop check in section 4.7.

# %% [markdown]
# ## 4. Models
# ### 4.1 Time-based split
# A random split would put hours from the same day in both train and test, and the lagged features would then leak. So the split is by date only:
#
# | Set | Months | Used for |
# |-|-|-|
# | Train | Jan 2024 to Jun 2025 | fitting, cross-validation for tuning |
# | Validation | Jul to Sep 2025 | model choice, picking the decision threshold |
# | Test | Oct to Dec 2025 | final score, used once in section 5 |
#
# Rows flagged `long_gap` are dropped here.

# %%
data = df[~df.long_gap & df.stress.notna()].sort_values(["timestamp_utc", "ba"]).copy()
data["ba"] = data.ba.astype(pd.CategoricalDtype(order))
X_cols = FEATURES + ["ba"]
sets = {s: (data.loc[data.split == s, X_cols], data.loc[data.split == s, "stress"].astype(int)) for s in ["train", "val", "test"]}
X_tr, y_tr = sets["train"]
X_va, y_va = sets["val"]
for s, (X, y) in sets.items():
    print(f"{s:5s}: {len(X):7,} rows, {y.sum():5,} stress hours ({y.mean() * 100:.2f}%)")

# %% [markdown]
# ### 4.2 Baselines
# A model is only useful if it beats something simple. Three baselines:
# 1. **Always negative.** Never raises an alert. Its PR-AUC equals the share of stress hours, and its ROC-AUC is 0.5.
# 2. **Forecast vs last week rule.** If tomorrow's forecast is lower than what actually happened at the same hour a week ago, the forecast may be too low. Score = demand 168 h ago / forecast - 1.
# 3. **Persistence rule.** If the forecast was badly low at this hour yesterday, it may be low again. Score = relative error 24 h ago.

# %%
P_TARGET = 0.30   # fixed precision for the "recall at precision" metric

def recall_at_precision(y, p, min_prec=P_TARGET):
    prec, rec, _ = precision_recall_curve(y, p)
    return rec[prec >= min_prec].max()

def scores(y, p):
    return {"PR-AUC": average_precision_score(y, p), "ROC-AUC": roc_auc_score(y, p),
            f"recall@P{P_TARGET:.2f}": recall_at_precision(y, p)}

baselines = {
    "Always negative": lambda d: np.zeros(len(d)),
    "Forecast vs last week rule": lambda d: (-d.DF_vs_lag168).fillna(0).values,
    "Persistence rule": lambda d: d.err_lag24.fillna(0).values,
}
rows = []
for name, f in baselines.items():
    for s in ["train", "val"]:
        d = data[data.split == s]
        rows.append({"model": name, "set": s, **scores(d.stress, f(d))})
pd.DataFrame(rows).set_index(["model", "set"]).round(3)

# %% [markdown]
# **What this shows:** Always negative gives a PR-AUC equal to the share of stress hours (0.030 on train, 0.018 on validation), which is the floor. The forecast vs last week rule only just beats it (0.047 and 0.036). The persistence rule is much stronger: PR-AUC 0.164 on train and 0.131 on validation, and ROC-AUC 0.798 on validation, which matches the mutual information result. On validation, though, persistence never reaches 30% precision, so its recall at that precision is 0.000. This is the bar the real models have to clear.

# %% [markdown]
# ### 4.3 Models tuned with time-series cross-validation
# Three models, from simple to flexible:
# - **Logistic regression:** a straight-line boundary. Needs scaling, so the scaler sits inside a pipeline and is only fit on the training part of each fold. The BA and the day of week are one-hot encoded for it, because a straight line cannot use a category code like 0 to 6 sensibly.
# - **Random forest:** many deep trees on random subsets, averaged.
# - **Histogram gradient boosting:** trees built one after another, each fixing the errors of the previous ones. It handles missing values and the BA category directly.
#
# All three use class weights (`balanced`) so the rare stress hours count as much in total as the normal hours. Tuning uses `TimeSeriesSplit` with 4 folds on the training set: each fold trains on earlier months and validates on the months right after, which copies how the model is used in practice. The tuning score is PR-AUC.
#
# For the random forest we add one tie-break rule: We take the smallest `max_depth` whose mean CV score is within 0.001 of the best one. Differences that small are noise, and a shallower forest is simpler and less likely to overfit.

# %%
num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
# Day of week is a category, not a quantity, so the linear model gets it one-hot encoded.
# The tree models keep it as a number: a split like dow >= 5 already picks out the weekend.
pre_linear = ColumnTransformer([("num", num_pipe, [f for f in FEATURES if f != "dow"]),
                                ("cat", OneHotEncoder(handle_unknown="ignore"), ["ba", "dow"])])
pre_tree = ColumnTransformer([("num", SimpleImputer(strategy="median"), FEATURES),
                              ("ba", OneHotEncoder(handle_unknown="ignore"), ["ba"])])
candidates = {
    "Logistic regression": (
        Pipeline([("pre", pre_linear), ("clf", LogisticRegression(class_weight="balanced", max_iter=3000))]),
        {"clf__C": [0.0000001, 0.000001, 0.00001, 0.0001, 0.001, 0.01, 0.1, 1.0]}),
    "Random forest": (
        Pipeline([("pre", pre_tree), ("clf", RandomForestClassifier(
            n_estimators=150, class_weight="balanced_subsample", max_samples=0.25,
            min_samples_leaf=50, n_jobs=-1, random_state=SEED))]),
        {"clf__max_depth": [6, 12, 20]}),
    "Gradient boosting": (
        HistGradientBoostingClassifier(class_weight="balanced", categorical_features="from_dtype",
                                       max_iter=200, early_stopping=False, random_state=SEED),
        {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [15, 63]}),
}
def shallowest_near_best(cv, tol=0.001):
    """Refit rule for the random forest: the smallest max_depth whose mean CV score is within tol of the best."""
    score = np.asarray(cv["mean_test_score"])
    depth = np.asarray(cv["param_clf__max_depth"], dtype=float)
    ok = score >= score.max() - tol
    return int(np.flatnonzero(ok)[np.argmin(depth[ok])])

tscv = TimeSeriesSplit(n_splits=4)
models, rows = {}, []
for name, (est, grid) in candidates.items():
    refit = shallowest_near_best if name == "Random forest" else True
    search = GridSearchCV(est, grid, scoring="average_precision", cv=tscv, n_jobs=1, refit=refit).fit(X_tr, y_tr)
    models[name] = search.best_estimator_
    cv = pd.DataFrame(search.cv_results_)
    print(f"{name}: best {search.best_params_}")
    print(cv[["params", "mean_test_score", "std_test_score"]].round(4).to_string(index=False), "\n")
    rows.append({"model": name, "CV PR-AUC (train folds)": search.cv_results_["mean_test_score"][search.best_index_],
                 "train PR-AUC": average_precision_score(y_tr, search.predict_proba(X_tr)[:, 1]),
                 "val PR-AUC": average_precision_score(y_va, search.predict_proba(X_va)[:, 1])})
pd.DataFrame(rows).set_index("model").round(3)

# %% [markdown]
# **What this shows:** Both tree models beat logistic regression in cross-validation (PR-AUC 0.217 for random forest and 0.213 for gradient boosting, against 0.175 for logistic regression). The spread between folds is large (standard deviation around 0.07 to 0.08), because each fold covers different months and some months have many more stress hours than others.
#
# Logistic regression is best with very strong regularization (C = 0.00001, CV PR-AUC 0.1754). The grid goes two steps further down on purpose, so the best value is not at its edge: at C = 0.000001 the score falls to 0.1541 and at C = 0.0000001 to 0.1488, so the peak is real and not a sign that the grid stopped too early. With such strong regularization the model mostly learns one base rate per BA, so the other features do not help it much in straight-line form.
#
# The random forest tie-break did not change the pick. Depth 12 had the best mean score (0.2171) and depth 20 was within 0.001 of it (0.2167), so the smaller one, depth 12, is kept.
#
# Random forest fits the training data much better than it scores on validation (0.344 vs 0.225), which is overfitting. Gradient boosting has a smaller gap (0.309 vs 0.265) and the best validation score.

# %% [markdown]
# ### 4.4 Learning curve
# To see whether more data would help, we train the gradient boosting model on the most recent 3, 6, 9, 12 and 18 months of the training period and score it on those same months and on validation.

# %%
best_gb = models["Gradient boosting"]
lc = []
for months in [3, 6, 9, 12, 18]:
    m = data.split.eq("train") & (data.timestamp_utc >= TRAIN_END - pd.DateOffset(months=months))
    Xm, ym = data.loc[m, X_cols], data.loc[m, "stress"].astype(int)
    est = HistGradientBoostingClassifier(**best_gb.get_params()).fit(Xm, ym)
    lc.append({"months": months, "rows": len(Xm), "train PR-AUC": average_precision_score(ym, est.predict_proba(Xm)[:, 1]),
               "val PR-AUC": average_precision_score(y_va, est.predict_proba(X_va)[:, 1])})
lc = pd.DataFrame(lc)

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(lc.rows, lc["train PR-AUC"], marker="o", color=PALETTE[0], label="training data")
ax.plot(lc.rows, lc["val PR-AUC"], marker="o", color=PALETTE[1], label="validation (Jul to Sep 2025)")
for _, r in lc.iterrows():
    ax.annotate(f"{r.months:.0f} mo", (r.rows, r["val PR-AUC"]), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=9)
ax.set_ylim(lc["val PR-AUC"].min() - 0.04, None)
ax.set_title("Learning curve, gradient boosting")
ax.set_xlabel("Training rows (most recent months before July 2025)")
ax.set_ylabel("PR-AUC (average precision)")
ax.legend()
plt.tight_layout()
plt.show()
lc.round(3)

# %% [markdown]
# **What this shows:** With only 3 months of data, the model fits its own training data well (0.514) but reaches only 0.214 on validation, so it is overfitting a small sample. As more months are added the training score falls and the validation score rises, to 0.265 with all 18 months. The two curves move towards each other but do not meet, and validation only went from 0.260 to 0.265 between 12 and 18 months. More data helps a little, but the remaining gap is mostly about what these features can explain, not about the amount of data.

# %% [markdown]
# ### 4.5 Hyperparameter curve
# Tree depth controls how complex the gradient boosting model can get. Shallow trees can underfit, very deep trees can memorize the training data.

# %%
hp = []
for depth in [1, 2, 3, 4, 6, 8, 12]:
    est = HistGradientBoostingClassifier(**{**best_gb.get_params(), "max_depth": depth, "max_leaf_nodes": None}).fit(X_tr, y_tr)
    hp.append({"max_depth": depth, "train PR-AUC": average_precision_score(y_tr, est.predict_proba(X_tr)[:, 1]),
               "val PR-AUC": average_precision_score(y_va, est.predict_proba(X_va)[:, 1])})
hp = pd.DataFrame(hp)

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(hp.max_depth, hp["train PR-AUC"], marker="o", color=PALETTE[0], label="training data")
ax.plot(hp.max_depth, hp["val PR-AUC"], marker="o", color=PALETTE[1], label="validation")
ax.set_title("Gradient boosting: tree depth vs score")
ax.set_xlabel("max_depth (levels per tree)")
ax.set_ylabel("PR-AUC (average precision)")
ax.set_xticks(hp.max_depth)
ax.legend()
plt.tight_layout()
plt.show()
hp.round(3)

# %% [markdown]
# **What this shows:** Depth 1 underfits: both scores are low (0.187 train, 0.156 validation). Validation is best at depth 4 (0.260). After that the training score keeps climbing, up to 0.951 at depth 12, while validation drops to 0.228. That is overfitting: deep trees memorize the training months. The tuned model limits each tree to 15 leaves, which is about as complex as a depth 4 tree, so it sits near the best point of this curve.

# %% [markdown]
# ### 4.6 Choosing the decision threshold on validation
# A model gives a probability, but an operator needs a yes or no. We pick the threshold on the **validation** set: the lowest probability cutoff where at least 30% of alerts are real stress hours, which gives the most recall at that precision. The test set is not used for this.

# %%
def pick_threshold(y, p, min_prec=P_TARGET):
    prec, rec, cut = precision_recall_curve(y, p)
    ok = prec[:-1] >= min_prec
    if ok.any():
        return cut[np.argmax(np.where(ok, rec[:-1], -1))]
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return cut[np.argmax(f1)]      # fallback if the precision target is never reached

val_scores = {n: m.predict_proba(X_va)[:, 1] for n, m in models.items()}
thresholds = {n: pick_threshold(y_va, p) for n, p in val_scores.items()}
best_name = max(val_scores, key=lambda n: average_precision_score(y_va, val_scores[n]))
for n, t in thresholds.items():
    pred = val_scores[n] >= t
    print(f"{n:20s} threshold {t:.3f}   val precision {y_va[pred].mean():.3f}   val recall {pred[y_va == 1].mean():.3f}")
print("\nbest model on validation PR-AUC:", best_name)

# %% [markdown]
# **What this shows:** At 30% precision, gradient boosting catches 33.0% of the validation stress hours with a threshold of 0.820, random forest 32.2% and logistic regression only 16.0%. The thresholds are well above 0.5 because the class weights push all probabilities up. Gradient boosting has the best validation PR-AUC, so it is the model we carry to the test set.

# %% [markdown]
# ### 4.7 Feature drop check on validation
# Mutual information in 3.8 looks at one feature at a time. Here we ask the trained gradient boosting model which features it actually uses on the validation months (permutation importance), drop the ones with an importance of 0.0005 or less, and retrain. We also try two hand-picked drops: the grid mix features (renewable share and net imports) and all calendar features. Only validation scores are used to judge this. The test scores for the same models are in 5.7.

# %%
gb_best = models["Gradient boosting"]
pi_v = permutation_importance(gb_best, X_va, y_va, scoring="average_precision", n_repeats=5, random_state=SEED, n_jobs=1)
imp_v = pd.Series(pi_v.importances_mean, index=X_cols).sort_values()
print("validation permutation importance, lowest 10:", imp_v.head(10).round(4).to_dict())
drop_v = [f for f in imp_v.index if f != "ba" and imp_v[f] <= 0.0005]
print("dropped (importance <= 0.0005):", drop_v)
CALENDAR = ["hour_sin", "hour_cos", "dow", "weekend", "holiday", "month_sin", "month_cos"]
feature_sets = {
    "all features": X_cols,
    "reduced set": [c for c in X_cols if c not in drop_v],
    "no renewable share, net imports": [c for c in X_cols if c not in ("ren_share_lag24", "net_import_lag24")],
    "no calendar features": [c for c in X_cols if c not in CALENDAR],
}
fs_models = {k: HistGradientBoostingClassifier(**gb_best.get_params()).fit(X_tr[c], y_tr) for k, c in feature_sets.items()}
pd.DataFrame({k: {"features": len(c), "val PR-AUC": average_precision_score(y_va, fs_models[k].predict_proba(X_va[c])[:, 1])}
              for k, c in feature_sets.items()}).T.round(3)

# %% [markdown]
# **What this shows:** Eight features have a validation importance of 0.0005 or less (D_lag168, holiday, month_sin, net_import_lag24, ren_share_lag24, weekend, month_cos, D_lag24). Dropping them leaves 13 inputs (the BA counts as one) and lowers validation PR-AUC a little, from 0.265 to 0.259. Dropping only renewable share and net imports gives 0.263, and dropping all calendar features gives 0.249. No smaller set beats the full set on validation, so we keep all features. The calendar features help as a group, even though each one looked weak on its own in 3.8.

# %% [markdown]
# ## 5. Evaluation on the test set
# Everything is fixed now: features, model settings and thresholds were chosen without the test months. This section uses the test set (October to December 2025) for the first and only time.
#
# ### 5.1 Train vs validation vs test

# %%
X_te, y_te = sets["test"]
proba = {s: {n: m.predict_proba(X)[:, 1] for n, m in models.items()} for s, (X, _) in sets.items()}
for name, f in baselines.items():
    for s in sets:
        proba[s][name] = f(data[data.split == s])
names = list(baselines) + list(models)
table = pd.DataFrame({(s, metric): {n: scores(sets[s][1], proba[s][n])[metric] for n in names}
                      for metric in ["PR-AUC", "ROC-AUC", f"recall@P{P_TARGET:.2f}"] for s in ["train", "val", "test"]})
table.round(3)

# %%
fig, ax = plt.subplots(figsize=(12, 5))
w = 0.27
x = np.arange(len(names))
for i, s in enumerate(["train", "val", "test"]):
    ax.bar(x + (i - 1) * w, table[(s, "PR-AUC")], width=w, color=PALETTE[i], label=s)
ax.set_xticks(x, names, rotation=20, ha="right")
ax.set_title("PR-AUC on train, validation and test")
ax.set_xlabel("Model")
ax.set_ylabel("PR-AUC (average precision)")
ax.legend(title="data set")
plt.tight_layout()
plt.show()

# %% [markdown]
# **What this shows:** On the test set gradient boosting has the best PR-AUC (0.351), then random forest (0.335), logistic regression (0.264) and the persistence rule (0.186). Always negative is 0.037. The recall at 30% precision follows the same order: 0.475, 0.466, 0.428 and 0.290.
#
# All models score higher on test than on validation. The test months are not easier to learn. They simply have twice as many stress hours (3.67% vs 1.82%), and PR-AUC rises when positives are more common. So comparing models inside one data set is fair, but comparing one model across data sets is not. Random forest has the largest drop from train to validation, so it overfits more than gradient boosting.
#
# Gradient boosting and random forest are close on test (0.351 vs 0.335). That gap is smaller than the bootstrap interval in 5.7, so we do not count gradient boosting as clearly better. It is the model used below because it had the best validation score.

# %% [markdown]
# ### 5.2 Confusion matrix and classification report
# For the best model on validation, at the threshold chosen on validation.

# %%
p_best = proba["test"][best_name]
pred_best = (p_best >= thresholds[best_name]).astype(int)
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(y_te, pred_best, display_labels=["normal", "stress"], cmap="Blues", ax=ax, colorbar=False)
ax.set_title(f"Test confusion matrix, {best_name.lower()}")
ax.set_xlabel("Predicted label")
ax.set_ylabel("True label")
ax.grid(False)
plt.tight_layout()
plt.show()
print(pd.crosstab(pd.Series(y_te.values, name="true"), pd.Series(pred_best, name="predicted")), "\n")
print(classification_report(y_te, pred_best, target_names=["normal", "stress"], digits=3))

# %% [markdown]
# **What this shows:** At the threshold picked on validation, the model catches 689 test stress hours and misses 919. It also raises 1,363 false alarms. For the stress class, precision is 0.336 and recall is 0.428, so the 30% precision target set on validation carried over to the test months. Accuracy is 0.948, but always negative is right on every normal hour, which is most of the test set, so accuracy says nothing useful here.

# %% [markdown]
# ### 5.3 Precision-recall and ROC curves (test)

# %%
CURVES = ["Forecast vs last week rule", "Persistence rule", "Logistic regression", "Random forest", "Gradient boosting"]
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
for n, c in zip(CURVES, PALETTE):
    prec, rec, _ = precision_recall_curve(y_te, proba["test"][n])
    axes[0].plot(rec, prec, color=c, label=f"{n} (AP {average_precision_score(y_te, proba['test'][n]):.3f})")
    fpr, tpr, _ = roc_curve(y_te, proba["test"][n])
    axes[1].plot(fpr, tpr, color=c, label=f"{n} (AUC {roc_auc_score(y_te, proba['test'][n]):.3f})")
axes[0].axhline(y_te.mean(), color="gray", linestyle="dashed", label=f"always negative ({y_te.mean():.3f})")
axes[0].axhline(P_TARGET, color="black", linestyle=":", linewidth=1, label=f"precision target {P_TARGET:.2f}")
axes[0].set_title("Precision-recall curve, test set")
axes[0].set_xlabel("Recall (share of stress hours caught)")
axes[0].set_ylabel("Precision (share of alerts that are right)")
axes[0].set_ylim(0, 1)
axes[1].plot([0, 1], [0, 1], color="gray", linestyle="dashed", label="random (AUC 0.5)")
axes[1].set_title("ROC curve, test set")
axes[1].set_xlabel("False positive rate")
axes[1].set_ylabel("True positive rate (recall)")
for ax in axes:
    ax.legend(loc="upper right" if ax is axes[0] else "lower right", fontsize=9)
plt.tight_layout()
plt.show()

# %% [markdown]
# **What this shows:** At very low recall the tree models are right most of the time: their few most confident alerts are almost all real stress hours. After that, precision falls steadily as more hours are flagged. Gradient boosting and random forest lie almost on top of each other. Logistic regression and persistence only get to about 30% precision at best, and the last-week rule stays close to the no-skill line. The ROC curves give the same order (0.867, 0.864, 0.812, 0.772, 0.695), but all of them look fairly good there. That is why ROC-AUC is only the secondary metric for this rare class.

# %% [markdown]
# ### 5.4 Recall per BA (test)

# %%
te = data[data.split == "test"][["ba"]].assign(y=y_te.values, pred=pred_best)
per_ba = te[te.y == 1].groupby("ba", observed=True).agg(stress_hours=("y", "size"), recall=("pred", "mean"))
per_ba["alerts"] = te.groupby("ba", observed=True).pred.sum()
per_ba["stress share in test %"] = te.groupby("ba", observed=True).y.mean() * 100
per_ba["precision"] = te[te.pred == 1].groupby("ba", observed=True).y.mean()
per_ba = per_ba.sort_values("recall")
fig, ax = plt.subplots(figsize=(13, 5))
bars = ax.bar(per_ba.index.astype(str), per_ba.recall * 100, color=PALETTE[0])
for b, n in zip(bars, per_ba.stress_hours):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"n={n}", ha="center", fontsize=8)
ax.set_title(f"Test recall per BA, {best_name.lower()} (n = stress hours in test)")
ax.set_xlabel("Balancing authority")
ax.set_ylabel("Recall (% of stress hours caught)")
ax.set_ylim(0, 105)
ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
plt.show()
per_ba.round(3)

# %% [markdown]
# **What this shows:** This is the most important plot for judging the model honestly. Recall is very uneven. CISO (0.891), NEVP (0.767) and AZPS (0.648) are caught well. Their forecast errors are large and repeat from one day to the next. For TVA, BPAT, PJM, ERCO and MISO the model catches **none** of the stress hours (PJM has only 2 stress hours in test, so it cannot be judged). These BAs have good forecasts with small misses that do not repeat, so yesterday's error says little about today.
#
# AZPS also shows drift: 13.632% of its test hours are stress hours, far above the 3% the cutoff was built for, so its forecast got worse in late 2025. PSCO is similar (10.721%). Part of the overall test score comes from these drifting BAs.

# %% [markdown]
# ### 5.5 Calibration (test)
# Calibration asks: when the model says 20%, does stress happen about 20% of the time? Class weights push probabilities up on purpose, so we expect the curves to sit below the diagonal.

# %%
fig, ax = plt.subplots(figsize=(7.5, 6))
for n, c in zip(["Logistic regression", "Random forest", "Gradient boosting"], PALETTE):
    frac, mean_p = calibration_curve(y_te, proba["test"][n], n_bins=10, strategy="quantile")
    ax.plot(mean_p, frac, marker="o", color=c, label=n)
ax.plot([0, 1], [0, 1], color="gray", linestyle="dashed", label="perfect calibration")
ax.set_title("Calibration on the test set (10 equal-size bins)")
ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed share of stress hours")
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# **What this shows:** All three curves sit far below the diagonal. Even in the highest bins, where the models predict probabilities above 0.6, only a small share of the hours are real stress hours. This is expected: the class weights tell the model to act as if stress hours were much more common. The ranking is still useful, and that is what PR-AUC measures, but the raw outputs should not be read as true probabilities. An operator who needs real probabilities would need an extra calibration step, for example isotonic regression fit on the validation months.

# %% [markdown]
# ### 5.6 Permutation importance (test)
# Permutation importance shuffles one feature at a time on the test set and measures how much PR-AUC drops. A big drop means the model really relies on that feature for data it has never seen.

# %%
pi = permutation_importance(models[best_name], X_te, y_te, scoring="average_precision", n_repeats=5,
                            random_state=SEED, n_jobs=1)
imp = pd.DataFrame({"mean": pi.importances_mean, "std": pi.importances_std}, index=X_cols).sort_values("mean")
fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(imp.index, imp["mean"], xerr=imp["std"], color=PALETTE[0])
ax.axvline(0, color="black", linewidth=0.8)
ax.set_title(f"Permutation importance on the test set, {best_name.lower()}")
ax.set_xlabel("Drop in PR-AUC when the feature is shuffled")
ax.set_ylabel("Feature")
plt.tight_layout()
plt.show()
imp.sort_values("mean", ascending=False).round(4)

# %% [markdown]
# **What this shows:** On data it has never seen, the model relies mostly on yesterday's error at the same hour (err_lag24: PR-AUC drops by 0.2576 when it is shuffled). The BA itself comes second (0.1045), which fits the per-BA results: knowing the operator tells the model how biased and how repeatable its forecast is. Next are the forecast compared with yesterday's demand (DF_vs_lag24, 0.0563) and the forecast level (DF_level, 0.0320). Renewable share and net imports have slightly negative importance (-0.0024 and -0.0016), so on the test set they add nothing. Section 5.7 checks this by retraining without them.

# %% [markdown]
# ### 5.7 Robustness checks
# The test score is one number from three months. These checks ask how much of it depends on a few BAs, on one month, on chance, and on the per-BA cutoff.
#
# **Test subsets.** The same trained model, scored on different groups of BAs. `base%` is the share of stress hours in the group (the PR-AUC of always negative). `alert prec` and `alert rec` are precision and recall at the threshold picked on validation.

# %%
te_df = data[data.split == "test"].copy()
te_df["ba_s"] = te_df.ba.astype(str)
te_df["p"] = proba["test"][best_name]
te_df["pers"] = proba["test"]["Persistence rule"]
te_df["y"] = y_te.values
thr_best = thresholds[best_name]

def eval_subset(mask, label):
    d = te_df[mask]
    out = {"subset": label, "BAs": d.ba_s.nunique(), "rows": len(d), "pos": int(d.y.sum()), "base%": round(d.y.mean() * 100, 2)}
    for nm, col in [("GB", "p"), ("Pers", "pers")]:
        out[f"{nm} PR"] = round(average_precision_score(d.y, d[col]), 3)
        out[f"{nm} ROC"] = round(roc_auc_score(d.y, d[col]), 3)
        out[f"{nm} r@P30"] = round(recall_at_precision(d.y, d[col]), 3)
    pred = d.p >= thr_best
    out["alert prec"] = round(d.y[pred].mean(), 3) if pred.any() else np.nan
    out["alert rec"] = round(pred[d.y == 1].mean(), 3)
    return out

BIASED = ["FPC", "LGEE", "CISO", "NEVP", "PSCO", "AZPS"]
WELL_FORECAST = ["TVA", "BPAT", "PJM", "ERCO", "MISO"]
subs = [(te_df.ba_s.notna(), "all 20"),
        (te_df.ba_s != "AZPS", "without AZPS"),
        (~te_df.ba_s.isin(["AZPS", "PSCO"]), "without AZPS, PSCO"),
        (~te_df.ba_s.isin(BIASED), "14 unbiased BAs"),
        (te_df.ba_s.isin(WELL_FORECAST), "TVA BPAT PJM ERCO MISO"),
        (te_df.ba_s.isin(["CISO", "NEVP", "AZPS"]), "CISO NEVP AZPS")]
pd.DataFrame([eval_subset(m, l) for m, l in subs]).set_index("subset")

# %% [markdown]
# **What this shows:** The overall test PR-AUC of 0.351 leans on a few BAs. Without AZPS it is 0.314, and without AZPS and PSCO it is 0.307. On the 14 BAs without a biased forecast it falls to 0.135 (base rate 2.43%), and only 0.192 of the alerts there are correct. For CISO, NEVP and AZPS together it is 0.633.
#
# The five well-forecast BAs (TVA, BPAT, PJM, ERCO, MISO) have 130 test stress hours between them. On them the model's PR-AUC is 0.023 against a base rate of 1.19%, ROC-AUC is 0.718, and none of its alerts there are correct. The model still beats the persistence rule in every group, but for some groups both are weak.
#
# **Test by month.**

# %%
te_df["m"] = te_df.timestamp_utc.dt.month
keep = ("rows", "pos", "base%", "GB PR", "Pers PR", "alert prec", "alert rec")
pd.DataFrame([{"month": m, **{k: v for k, v in eval_subset(te_df.m == m, str(m)).items() if k in keep}}
              for m in [10, 11, 12]]).set_index("month")

# %% [markdown]
# **What this shows:** The model beats persistence in each of the three test months. PR-AUC is highest in October (0.418) and lowest in December (0.309), even though December has the most stress hours (695, or 4.69% of hours). Alert precision stays between 0.303 and 0.369 every month, so the 30% target picked on validation held up month by month.
#
# **Bootstrap confidence intervals.** Hours on the same day are not independent, so we resample whole test days (300 times, with replacement) and recompute PR-AUC each time. The spread of those 300 values gives a 95% interval.

# %%
rng = np.random.default_rng(SEED)
days = te_df.timestamp_utc.dt.normalize()
idx_by_day = [np.where(days.values == d)[0] for d in days.unique()]
yv = te_df.y.values
scores_by = {"GB": te_df.p.values, "RF": proba["test"]["Random forest"], "Pers": te_df.pers.values}
boot = {k: [] for k in scores_by}
for _ in range(300):
    pick = rng.integers(0, len(idx_by_day), len(idx_by_day))
    ii = np.concatenate([idx_by_day[k] for k in pick])
    for k, sc in scores_by.items():
        boot[k].append(average_precision_score(yv[ii], sc[ii]))
boot = {k: np.array(v) for k, v in boot.items()}
ci = lambda a: np.round(np.percentile(a, [2.5, 97.5]), 3)
print("PR-AUC 95% CI   GB", ci(boot["GB"]), "| RF", ci(boot["RF"]), "| Pers", ci(boot["Pers"]))
print("GB - Pers  diff CI", ci(boot["GB"] - boot["Pers"]), "| share of resamples GB > Pers", round((boot["GB"] > boot["Pers"]).mean(), 3))
print("GB - RF    diff CI", ci(boot["GB"] - boot["RF"]), "| share of resamples GB > RF", round((boot["GB"] > boot["RF"]).mean(), 3))

# %% [markdown]
# **What this shows:** The 95% interval for the test PR-AUC is 0.310 to 0.391 for gradient boosting, 0.294 to 0.377 for random forest and 0.156 to 0.223 for persistence. Gradient boosting beats persistence in every resample, and the interval for their difference (0.136 to 0.187) is far from zero, so that gain is real.
#
# Gradient boosting against random forest is a different story. The interval for their difference runs from -0.001 to 0.032 and includes zero, and the gap between them (0.351 vs 0.335) is much smaller than the width of either model's own interval. So we cannot say gradient boosting is better than random forest. On this test set they are about equal.
#
# **A fixed cutoff on the 14 unbiased BAs.** The per-BA cutoff could hide a weakness: a BA with very few stress hours in test (like PJM) cannot be judged. As a second label, we drop the six biased BAs and use one shared cutoff, the 97th percentile of the pooled training errors of the other 14. Then we retrain gradient boosting with the same settings and pick a new threshold on validation.

# %%
clean14 = [b for b in order if b not in BIASED]
dd = data[data.ba.astype(str).isin(clean14)].copy()
Xfix = dd[dd.split == "train"].err.quantile(0.97)
dd["y2"] = (dd.err > Xfix).astype(int)
print("pooled training 97th percentile cutoff (%):", round(Xfix * 100, 2), "| positive % by split:",
      {s: round(dd[dd.split == s].y2.mean() * 100, 2) for s in ["train", "val", "test"]})
parts = {s: dd[dd.split == s] for s in ["train", "val", "test"]}
est = HistGradientBoostingClassifier(**gb_best.get_params()).fit(parts["train"][X_cols], parts["train"].y2)
pv2 = est.predict_proba(parts["val"][X_cols])[:, 1]
pt2 = est.predict_proba(parts["test"][X_cols])[:, 1]
t2 = pick_threshold(parts["val"].y2, pv2)
pers_abs = (parts["test"].err_lag24 * parts["test"].thr).fillna(0).values   # yesterday's error in %, not relative
yt2 = parts["test"].y2.values
pred2 = pt2 >= t2
print({"GB PR": round(average_precision_score(yt2, pt2), 3), "GB ROC": round(roc_auc_score(yt2, pt2), 3),
       "Pers PR": round(average_precision_score(yt2, pers_abs), 3), "Pers ROC": round(roc_auc_score(yt2, pers_abs), 3),
       "base": round(yt2.mean(), 4), "alert prec": round(yt2[pred2].mean(), 3) if pred2.any() else None,
       "alert rec": round(pred2[yt2 == 1].mean(), 3), "val pos": int(parts["val"].y2.sum()), "test pos": int(yt2.sum())})
r2 = pd.DataFrame({"ba": parts["test"].ba.astype(str).values, "y": yt2, "pred": pred2.astype(int)})
print("per-BA recall (fixed cutoff):", r2[r2.y == 1].groupby("ba").pred.mean().round(2).to_dict())
print("per-BA positives:", r2.groupby("ba").y.sum().to_dict())

# %% [markdown]
# **What this shows:** With one shared cutoff (7.47% above forecast) the label is much steadier over time: 3.0% of training hours, 2.69% of validation hours and 2.72% of test hours are positive. The retrained model reaches test PR-AUC 0.261 and ROC-AUC 0.881, against 0.147 and 0.77 for persistence, so it still beats the baseline. But at the threshold picked on validation only 0.186 of its alerts are correct, not the 0.30 it was tuned for, while recall is 0.544.
#
# Under this label PJM has 37 test stress hours and the model catches 70% of them. TVA, BPAT, ERCO and MISO have almost no hours above the shared cutoff (1, 7, 12 and 0), and the model catches none of the ones they have.
#
# **Feature drop check on test.** The four feature sets chosen in 4.7, now scored on the test months.

# %%
pd.DataFrame({k: {"features": len(c),
                  "val PR-AUC": average_precision_score(y_va, fs_models[k].predict_proba(X_va[c])[:, 1]),
                  "test PR-AUC": average_precision_score(y_te, fs_models[k].predict_proba(X_te[c])[:, 1]),
                  "test ROC-AUC": roc_auc_score(y_te, fs_models[k].predict_proba(X_te[c])[:, 1]),
                  "test recall@P0.30": recall_at_precision(y_te, fs_models[k].predict_proba(X_te[c])[:, 1])}
              for k, c in feature_sets.items()}).T.round(3)

# %% [markdown]
# **What this shows:** On test the four sets are close. The reduced set (0.353) and the set without renewable share and net imports (0.356) are slightly above the full set (0.351), and the set without calendar features is lower (0.335). These gaps are much smaller than the bootstrap interval above, so we stay with the choice made on validation and keep all features. Renewable share and net imports could be dropped without any loss.

# %% [markdown]
# ## 6. Discussion
# ### Findings
# - We built a classifier that flags, at forecast time, the hours where demand will come in above a BA's own forecast by more than that BA's usual worst miss (97th percentile of its training errors).
# - On the test months (October to December 2025), histogram gradient boosting reaches PR-AUC 0.351 and ROC-AUC 0.867. The best baseline, the persistence rule, reaches 0.186 and 0.772, and always negative 0.037. At the threshold chosen on validation the model catches 42.8% of test stress hours (recall 0.428), and 33.6% of its alerts are correct (precision 0.336).
# - Random forest is about as good (test PR-AUC 0.335). The gap to gradient boosting is smaller than the bootstrap interval, so we do not call either one the clear winner.
# - The strongest signal is that forecast errors repeat. Yesterday's error at the same hour is the top feature in both mutual information and permutation importance. Renewable share and net imports add nothing. Calendar features help a little as a group (test PR-AUC 0.351 with them, 0.335 without).
# - The learning curve and the depth curve show overfitting for small data and deep trees. The tuned model sits close to the best depth, and its train, validation and test scores are close enough that we trust the test number.
#
# ### Does the model really beat the baseline?
# Overall, yes. The best model's PR-AUC is above the persistence rule on train, validation and test, and in every bootstrap resample of the test days (difference interval 0.136 to 0.187).
#
# But the gain is not spread evenly. It comes mostly from BAs whose forecasts are biased or drifting (CISO, NEVP, AZPS, PSCO). Without AZPS and PSCO the test PR-AUC drops from 0.351 to 0.307, and on the 14 BAs without a biased forecast it is only 0.135.
#
# The five BAs with the best forecasts (TVA, BPAT, PJM, ERCO, MISO) have 130 test stress hours between them. On those hours the model's PR-AUC is 0.023 against a base rate of 1.19%, and its ROC-AUC is 0.718. So it ranks them a little better than chance, but not enough to be useful. For TVA, BPAT, ERCO and MISO the model has little skill. PJM is a different case. Its cutoff is 9.93%, and only 2 of its test hours go above it, which is too few to judge. With one shared cutoff instead (section 5.7), PJM has 37 test stress hours and the fixed-cutoff model catches 70% of them. That model is not a clean win either: at its validation threshold, only 0.186 of its alerts were correct, not the 0.30 it was tuned for.
#
# ### Limits
# - **No weather data.** Temperature is the main reason demand surprises the forecast, and EIA-930 does not include it. Most of the misses the model cannot explain are probably weather that the BA's forecast also did not see.
# - **Only 20 BAs and 2 years.** July to December appear only once in training, so seasonal patterns are learned from a single year.
# - **The label drifts.** Validation had 1.82% stress hours and test 3.67%, while the cutoffs were built for 3%. AZPS and PSCO had many more stress hours in the test months. A cutoff learned once will slowly go out of date.
# - **Forecast timing.** We assumed the day-ahead forecast is published before the day starts and only used actual data from 24 hours back or older. The exact publishing time differs by BA, so in real use a few lag features might be a little older than here.
# - **Probabilities are not calibrated**, because of the class weights.
#
# ### Next steps
# 1. Add weather forecasts (temperature, humidity) for each BA's area. This is the most likely big gain.
# 2. Train per-BA models, or models per group of similar BAs, since the BAs behave so differently.
# 3. Move from day-ahead to hour-ahead prediction using the latest actual demand. Errors repeat from hour to hour, so this should be much easier.
# 4. Update the stress cutoffs on a rolling window so the label follows drift, and calibrate the probabilities on the validation months.
