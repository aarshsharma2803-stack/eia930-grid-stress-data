# Predicting Grid Stress Hours from EIA-930 Data

Pattern Recognition, Project 4
Team: Aarsh Sharma, Krish Patel

Every hour, each US power grid operator (balancing authority, or BA) publishes a forecast of electricity demand, and later reports the actual demand. When demand comes in well above the forecast, the operator has to find extra power fast. This project predicts those hours ahead of time, using only information that is known when the day-ahead forecast is published.

## The question

**Will this hour be a grid stress hour, predicted at forecast time?**

The forecast error for hour t is `(demand - forecast) / forecast`. An hour is a **stress hour** when that error is above the BA's own 97th percentile of training errors. Only under-forecasting counts, because that is the dangerous direction.

The cutoff is set per BA because some forecasts are biased. For FPC the median error is about +30%, so one shared cutoff would mark almost every FPC hour as stress. The cutoffs run from 2.60% (MISO) to 42.53% (FPC) and use training months only.

## Data

- **Source:** U.S. Energy Information Administration, Open Data bulk download, Hourly Electric Grid Monitor (form EIA-930): https://api.eia.gov/bulk/EBA.zip
- **Scope:** 20 large BAs, January 2024 to December 2025, one row per BA per hour (350,880 rows).
- **Columns:** demand (D), day-ahead demand forecast (DF), net generation (NG), total interchange (TI), net generation by fuel (NG_SUN, NG_WND, NG_WAT, NG_NUC, NG_NG, NG_COL, NG_OTH), CO2 emissions (CO2_EM, metric tons; dropped in the notebook because it is mostly empty).
- **BAs:** PJM, MISO, ERCO, SWPP, SOCO, CISO, TVA, NYIS, FPL, ISNE, DUK, CPLE, BPAT, FPC, PACE, PSCO, NEVP, LGEE, AZPS, SRP.

## Method

1. **Cleaning.** Impossible values are set to missing: zero, negative or extreme demand and forecasts, forecasts stuck at one value for 4+ hours, demand more than double or less than half its forecast, and extreme interchange. One example is a TVA hour with almost 10 million MWh of demand. Gaps of 3 hours or less are interpolated. Longer gaps are flagged and dropped (0.36% of rows).
2. **Features.** All are known at forecast time: calendar (hour, day of week, month, holidays, in local time), the forecast itself, demand 24 h and 168 h earlier, recent forecast errors, renewable share and net imports 24 h earlier, and the BA. Nothing from hour t or later is used except the forecast for hour t.
3. **Split by time, never at random.**
   - Train: Jan 2024 to Jun 2025
   - Validation: Jul to Sep 2025 (model choice and decision threshold)
   - Test: Oct to Dec 2025 (used once)
4. **Models.** Baselines (always negative, a forecast vs last week rule, a persistence rule), logistic regression, random forest, and histogram gradient boosting. All use class weights for the rare positives and are tuned with `TimeSeriesSplit` cross-validation.
5. **Metrics.** PR-AUC is the main metric. Recall at 30% precision and ROC-AUC are secondary. Accuracy is not used, because always saying "no stress" is about 97% accurate.

## Results (test set, Oct to Dec 2025)

| Model | PR-AUC | ROC-AUC | Recall at 30% precision |
|-|-|-|-|
| Always negative | 0.037 | 0.500 | 0.000 |
| Persistence rule | 0.186 | 0.772 | 0.290 |
| Logistic regression | 0.264 | 0.812 | 0.428 |
| Random forest | 0.335 | 0.864 | 0.466 |
| Gradient boosting | 0.351 | 0.867 | 0.475 |

- At the threshold picked on validation, gradient boosting catches 42.8% of test stress hours, and 33.6% of its alerts are correct.
- It beats the persistence rule in every one of 300 bootstrap resamples of the test days.
- It is **not** clearly better than random forest. The 95% interval for their difference is -0.001 to 0.032, which includes zero.
- The strongest signal is that forecast errors repeat: yesterday's error at the same hour is the top feature.
- The gain is uneven across BAs. The model works well where forecast errors are large and repeat (CISO, NEVP, AZPS). It has little skill for the best-forecast BAs (TVA, BPAT, ERCO, MISO). PJM has only 2 test stress hours, too few to judge.

## Files

| File | What it is |
|-|-|
| `final_project.ipynb` | The project notebook, saved with all outputs. Runs top to bottom in Colab. |
| `final_project.py` | The same notebook as a plain Python file (jupytext percent format). |
| `eba_hourly_wide.csv.gz` | The compact hourly data file (8.5 MB) the notebook loads. |
| `prep_wide.py` | Builds `eba_hourly_wide.csv.gz` from the EIA bulk file. |
| `presentation.pdf` | The 8-slide final presentation (4 to 5 minutes), exported as PDF. |

## How to run

### Option A: Google Colab (easiest)

1. Go to https://colab.research.google.com and choose **File > Open notebook > GitHub**.
2. Paste this repository's URL and open `final_project.ipynb`.
3. Choose **Runtime > Run all**.
4. Wait for the first code cell. In Colab it installs scikit-learn 1.9.1, the version the saved outputs come from.
5. The loading cell (section 1.2) downloads `eba_hourly_wide.csv.gz` from this repository by itself.
   - If the download fails, an upload button appears. Download `eba_hourly_wide.csv.gz` from this repository and upload it there.
6. Wait for the run to finish. It takes about 6 minutes on Colab's 2 CPUs. All 48 code cells should run with no errors and draw 23 figures.

### Option B: on your own computer

1. Install Python 3.12.
2. Clone the repository and go into it:
   ```bash
   git clone https://github.com/aarshsharma2803-stack/eia930-grid-stress-data.git
   cd eia930-grid-stress-data
   ```
3. Create a virtual environment and activate it:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
   On Windows, run `.venv\Scripts\activate` instead of `source .venv/bin/activate`.
4. Install the packages:
   ```bash
   pip install pandas numpy scikit-learn==1.9.1 matplotlib jupyter
   ```
5. Run the whole notebook on a fresh kernel. It saves the outputs into the same file:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace final_project.ipynb
   ```
6. Open it to read the results:
   ```bash
   jupyter notebook final_project.ipynb
   ```

The data file is already in the repository, so no download is needed.

### Option C: rebuild the data file from EIA (optional)

You only need this to recreate `eba_hourly_wide.csv.gz` from the raw data.

1. Download `EBA.zip` (about 708 MB) from https://api.eia.gov/bulk/EBA.zip.
2. With the environment from Option B active, run:
   ```bash
   python prep_wide.py path/to/EBA.zip eba_hourly_wide.csv.gz
   ```
   Without the second argument, the script writes to `~/Downloads/eba_hourly_wide.csv.gz`.
3. Wait about a minute. The script reads the file one line at a time, so it needs little memory.
4. Check that it prints `total rows: 350,880` and `17544` rows for each BA.

Note: EIA updates EBA.zip every day and sometimes revises past values. So a file rebuilt later can differ slightly from the one in this repository.

## Reproducibility

All randomness uses a fixed seed. With scikit-learn 1.9.1 the gradient boosting, logistic regression and baseline results are identical across machines. Random forest scores can move in the third decimal across numpy builds (for example 0.224 instead of 0.225 on validation). This does not change any conclusion.

## Limits

- **No weather data:** EIA-930 has no temperature, which is the main driver of demand surprises.
- **Small sample:** only 20 BAs and 2 years, so July to December appear once in training.
- **Label drift:** stress hours were 1.82% of validation and 3.67% of test hours, against 3% in training.
- **Uncalibrated probabilities:** the class weights inflate the probabilities, so the model is useful for ranking hours, not as true probabilities.
