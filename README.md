# MicroClimate

A Streamlit tool for analysing daily weather data for UAE locations. It uses the
NASA POWER daily point API and can also work offline with saved data or the bundled
sample.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Requires Python 3.9+ and internet access for live NASA POWER data.

## Pages

- **Overview** - summary statistics, data quality and automatic insights.
- **Weather trends** - daily and monthly temperature, humidity and rainfall charts.
- **Location comparison** - two to seven locations compared on the same dates and units.
- **Seasonal analysis** - meteorological season statistics and charts.
- **Anomaly detection** - Z-score and IQR, with calendar-month or whole-dataset baseline.
- **Correlation analysis** - Pearson and Spearman results with plain-language interpretation.
- **Data management** - NASA retrieval, CSV upload, saved datasets and exports.

## Data notes

- NASA POWER values are **gridded meteorological estimates, not station measurements**.
- Missing values are excluded from calculations. A missing rainfall day is **never treated as zero**.
- Physically impossible values are set to missing and reported.
- `weather_data.csv` is a clearly labelled **synthetic illustrative sample**, not real weather.
- Offline fallback order: live API, then a matching saved dataset, then the sample (if enabled).
- Anomalies and correlations show statistical associations, not proof of cause or error.

## CSV upload

Required columns: `date`, `temperature`, `humidity`, `rainfall`. Optional columns:
`location`, `latitude`, `longitude`. Common aliases are recognised.

Invalid dates, duplicates, non-numeric values and impossible values are handled and
reported before the dataset is activated. A template is available in the app.

## Project files

```text
app.py             Streamlit application
requirements.txt   Python dependencies
weather_data.csv   Synthetic sample dataset
README.md          Documentation
saved_data/        Created when datasets are saved
```

The app was checked with Streamlit AppTest, live and offline data, CSV upload, saved
datasets and export payloads. Browser download clicks and a full browser network
disconnection were not tested end-to-end.

Data: NASA Langley Research Center POWER project, <https://power.larc.nasa.gov/>.
