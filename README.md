# MicroClimate — A Local Climate Analysis and Visualisation Tool

MicroClimate is a Streamlit web application for exploring daily weather data for
locations in the United Arab Emirates. It was built as a Grade 11 Computer Science
capstone project and uses real **NASA POWER** data on request, together with a
clearly labelled synthetic sample for offline demonstrations.

---

## Quick start

Requirements: Python 3.9 or newer, and an internet connection for live NASA POWER
retrieval.

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

# 2. Install the dependencies
pip install -r requirements.txt

# 3. Launch the app
streamlit run app.py
```

Streamlit opens the application at `http://localhost:8501`.

Tested with Python 3.9.13, Streamlit 1.50.0, pandas 2.1.1, NumPy 1.24.4,
Plotly 5.9.0, Requests 2.28.1 and SciPy 1.9.1.

---

## What the app does

The sidebar switches between seven pages. All pages work on the **active dataset**,
so a new NASA retrieval or CSV upload updates every view.

| Page | Purpose |
| --- | --- |
| **Overview** | Average temperature and humidity, total rainfall, highest and lowest temperature, hottest and coldest month, location, period, source, observation count, data-quality notes and automatically generated insights. |
| **Weather trends** | Six interactive charts: daily temperature, monthly mean temperature, daily humidity, monthly mean humidity, daily rainfall and monthly rainfall totals. A date-range filter is applied before chart statistics are calculated. |
| **Location comparison** | Two to seven UAE locations compared on the **same dates** and in the same units. Includes a statistical summary, monthly temperature and rainfall charts, source labels and missing-day counts. |
| **Seasonal analysis** | Winter, spring, summer and autumn statistics using meteorological seasons, with tables, charts and an explanation of the definitions. |
| **Anomaly detection** | Z-score and/or IQR detection with a calendar-month or whole-dataset baseline. Statistical outliers are reported separately from physically impossible values. |
| **Correlation analysis** | Temperature–humidity and temperature–rainfall scatter plots, Pearson and Spearman coefficients, p-values and plain-language interpretation. Correlation is explicitly distinguished from causation. |
| **Data management** | NASA POWER retrieval, CSV upload and validation, saved datasets, data viewer, processed-CSV download and analysis-summary download. |

The design uses a light workspace, white cards, red accents and a consistent chart
style. Sidebar navigation collapses automatically on narrow screens.

---

## Project files

```text
app.py             The complete Streamlit application
requirements.txt   Python dependencies
weather_data.csv   Bundled synthetic sample dataset
README.md          This file
saved_data/        Created automatically when a dataset is saved
```

`saved_data/` is not required in advance. Each saved dataset consists of a CSV file
and a JSON metadata file. The folder is created on first use.

---

## Data sources

### NASA POWER

Live data comes from the NASA POWER **daily point** API:

```text
https://power.larc.nasa.gov/api/temporal/daily/point
```

Parameters requested:

- **T2M** — mean air temperature at 2 m above ground, °C
- **RH2M** — relative humidity at 2 m, %
- **PRECTOTCORR** — corrected total daily precipitation, mm/day

Locations are selected from seven UAE presets (Dubai, Abu Dhabi, Sharjah, Ajman,
Ras Al Khaimah, Fujairah, Al Ain) or entered as custom coordinates. Retrieval
supports up to about ten years at once; long ranges are split into one-year API
requests. Successful API responses are cached for six hours and saved locally for
offline use. The interface records the retrieval time.

**Important:** NASA POWER values are **gridded meteorological estimates** (MERRA-2
based), not direct readings from a nearby weather station. They are appropriate for
regional climate analysis, but they are not station observations.

### Missing values and rainfall

NASA POWER uses a fill value (usually −999) for missing data. MicroClimate converts
these values to missing (`NaN`) and excludes them from calculations. A missing
rainfall day is **never treated as zero**. Rainfall totals and averages report how
many days were excluded, and monthly rainfall uses `sum(min_count=1)` so an
all-missing month stays missing instead of becoming 0 mm. Blank cells in tables
represent missing observations, not zeros.

### Quality checks

Values outside physically possible ranges are treated as **confirmed data errors**,
set to missing before analysis and listed in the interface:

- temperature: −60 °C to 60 °C
- relative humidity: 0 % to 100 %
- daily rainfall: 0 mm to 2000 mm

These records are kept separately from statistical outliers. An unusual but
physically plausible reading may be a real heatwave or storm; the app does not call
it a measurement error.

### Bundled sample dataset

`weather_data.csv` is a **synthetic illustrative dataset**, not real weather. It
contains daily data for seven UAE locations from 1 January 2022 to 31 December 2024,
calibrated to NASA POWER monthly climatology so that the app can be demonstrated
without internet access.

The file is always labelled **"Illustrative sample"** in the interface. It includes
a small number of deliberately missing values and physically impossible values so
the data-quality controls can be demonstrated. Do not present these values as real
observations.

---

## Offline behaviour

When NASA POWER is unavailable, the application can continue with local data:

1. **Live NASA POWER API** — used when the internet connection is available.
2. **Saved dataset** — the newest locally saved dataset for that location that
   covers the requested date range.
3. **Illustrative sample** — used only if no live or saved data is available and
   fallback is enabled (the default).

Location comparisons label each location with its actual source and show a warning
when any location uses saved or illustrative data. Dataset cards in the sidebar and
the "About this data" note also state the source.

If the bundled sample file is missing, the app still launches, and NASA retrieval and
CSV upload remain available.

---

## CSV upload format

Upload a CSV with one row per day. Column names are matched flexibly, so common
variants such as `temp`, `T2M`, `rh`, `humidity`, `precip`, `rain` or `rainfall` are
recognised.

Required concepts:

| Column | Meaning | Example |
| --- | --- | --- |
| `date` | Observation date, ideally `YYYY-MM-DD` | `2024-01-01` |
| `temperature` | Daily mean temperature in °C | `24.5` |
| `humidity` | Relative humidity in % (0–100) | `62` |
| `rainfall` | Daily precipitation in mm (0 or greater) | `0.0` |

Optional columns: `location`, `latitude`, `longitude`. These improve labels and
metadata.

Validation performs these steps and reports every issue:

- unreadable dates are dropped;
- duplicate dates are removed, keeping the last row;
- non-numeric weather values are treated as missing;
- rows with no weather values at all are removed;
- physically impossible values are set to missing and listed;
- missing-value counts are shown before the dataset is activated.

A downloadable template is available inside **Data management → CSV upload**. The
uploaded file is processed in memory; a local copy is saved only if "Save a local
copy" is ticked.

---

## How the analysis works

- **Monthly values** are grouped by calendar month. Monthly means ignore missing
  days; monthly rainfall totals ignore missing days rather than adding zero.
- **Seasons** use meteorological month groups: winter (Dec–Feb), spring (Mar–May),
  summer (Jun–Aug) and autumn (Sep–Nov). December of one year is grouped with
  January and February of the next; statistics pool all years present.
- **Anomaly detection**
  - *Z-score* flags observations whose departure from the baseline is at least the
    chosen number of standard deviations away.
  - *IQR* flags departures outside Q1 − k × IQR or Q3 + k × IQR.
  - The default **calendar-month baseline** compares each day with the average for
    the same calendar month, removing the normal seasonal cycle. A **whole-dataset
    baseline** compares every value with one overall mean.
  - Z-score is the default method because IQR fences can be unstable when many
    rainfall readings are exactly zero. Both methods are selectable.
  - Flagged values are statistically unusual, not automatically wrong.
- **Correlation** reports Pearson's *r* (linear association), Spearman's ρ (rank
  association), *R²* (explained variance share) and p-values. These measure
  association only; they cannot establish causation.
- **Comparisons** intersect the dates available for every selected location, so all
  summary statistics use the same time window and units. Missing rainfall days are
  excluded and counted.

All statistics and insights are calculated from the active dataset at run time. No
analytical results are hardcoded.

---

## Testing performed

The following was tested during development:

- launched the app with `streamlit run app.py`; the health endpoint returned HTTP 200;
- rendered all seven pages with Streamlit `AppTest` without exceptions;
- live NASA POWER requests for a 7-day range and a 731-day range split into
  one-year requests (731 unique daily rows returned), including retrieval for custom
  coordinates;
- NASA API form validation for a reversed date range and a range longer than ten years;
- NASA API error handling for an unreachable endpoint and invalid coordinates;
- every trend chart option and a custom date range;
- anomaly detection with temperature, humidity and rainfall, both baselines, Z-score
  and IQR, threshold changes, and the no-method error message;
- comparison logic and results for three locations offline, nested date ranges,
  out-of-range requests, and fallback disabled;
- a live two-location API comparison through the Streamlit interface (7 shared
  dates);
- saved-dataset creation, listing, loading, metadata round-trip and deletion;
- CSV upload through the interface with a 10-row file, validation report and dataset
  activation; the save-copy option was unchecked;
- CSV validation logic for bad dates, duplicates, non-numeric values, physically
  impossible values, missing columns and flexible column names;
- generated processed-CSV and analysis-summary payloads, and the presence of their
  download buttons;
- startup and navigation with the sample file temporarily removed;
- visual checks of the Overview, Weather trends and Anomaly detection pages at a
  narrow (mobile-width) browser size.

Not tested end-to-end: actually clicking a download in a browser and opening the
saved file (the generated payloads and buttons were tested), and a full network
disconnection in a browser session (the offline data path was tested directly and
its results were rendered in the interface).

---

## Limitations

- NASA POWER data are gridded estimates and may differ from local station readings.
- Daily data may lag a few days behind the current date.
- The free NASA POWER service can be slow or rate-limited; the app reports HTTP
  errors and offers offline fallbacks.
- Statistical anomaly thresholds are choices, not objective truth. Change the
  baseline and thresholds to test sensitivity.
- Correlations are observational and do not demonstrate cause and effect.
- The bundled sample is synthetic and must never be described as real weather.

---

## Data acknowledgement

NASA POWER data are provided by the NASA Langley Research Center (LaRC) Prediction
Of Worldwide Energy Resources (POWER) project:

> NASA Langley Research Center (LaRC) POWER Project, NASA Prediction Of Worldwide
> Energy Resources, <https://power.larc.nasa.gov/>
