# Predicting grid stress hours from EIA-930 data

Pattern Recognition, Project 4. Team: Aarsh Sharma, Krish Patel.

A classifier that predicts, at the time the day-ahead demand forecast is published, whether an hour will be a grid stress hour: actual demand above the balancing authority's own forecast by more than that BA's usual worst error.

## Files

| File | What it is |
|-|-|
| `final_project.ipynb` | The project notebook, saved with all outputs. Runs top to bottom in Colab. |
| `final_project.py` | The same notebook as a plain Python file (jupytext percent format). |
| `eba_hourly_wide.csv.gz` | Hourly data for 20 balancing authorities, 2024 to 2025: demand (D), day-ahead forecast (DF), net generation (NG), total interchange (TI), net generation by fuel (NG_*), CO2 emissions (CO2_EM, metric tons). |
| `prep_wide.py` | Builds `eba_hourly_wide.csv.gz` from the EIA bulk file. |

## Running it

Open `final_project.ipynb` in Colab and run all cells. The notebook downloads the data file from this repository. In Colab it also installs scikit-learn 1.9.1, the version the saved outputs come from.

To rebuild the data file, download EBA.zip from https://api.eia.gov/bulk/EBA.zip and run `python prep_wide.py path/to/EBA.zip`.

## Data source

U.S. Energy Information Administration, Open Data bulk download, Hourly Electric Grid Monitor (form EIA-930).
