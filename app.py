"""
MicroClimate — A Local Climate Analysis and Visualisation Tool
==============================================================

A Grade 11 Computer Science capstone project that retrieves daily weather
data from NASA POWER, validates and stores it, and presents climate analysis
through an interactive Streamlit dashboard.

Run with:
    streamlit run app.py

Data source:
    NASA POWER daily point API (gridded meteorological estimates).

The bundled weather_data.csv is an ILLUSTRATIVE synthetic dataset. It is
clearly labelled as such and is not presented as real observations.
"""

from __future__ import annotations

import html
import io
import json
import re
import textwrap
import time
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from scipy import stats as scipy_stats

# ---------------------------------------------------------------------------
# Paths and fixed settings
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_PATH = BASE_DIR / "weather_data.csv"
SAVED_DIR = BASE_DIR / "saved_data"

NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
NASA_PARAMETERS = ["T2M", "RH2M", "PRECTOTCORR"]
CACHE_TTL_SECONDS = 6 * 60 * 60          # reuse API responses for six hours
REQUEST_TIMEOUT = (10, 60)               # (connect seconds, read seconds)
MAX_API_RANGE_DAYS = 3653                # ten years
CHUNK_DAYS = 365                         # split long requests into one-year blocks

CANONICAL_COLUMNS = ["date", "temperature", "humidity", "rainfall"]
NUMERIC_COLUMNS = ["temperature", "humidity", "rainfall"]
API_TO_COLUMN = {"T2M": "temperature", "RH2M": "humidity", "PRECTOTCORR": "rainfall"}

VAR_META = {
    "temperature": {
        "label": "Temperature", "unit": "°C", "color": "#C8102E",
        "decimals": 1, "min": -60.0, "max": 60.0,
    },
    "humidity": {
        "label": "Humidity", "unit": "%", "color": "#2B6E8C",
        "decimals": 1, "min": 0.0, "max": 100.0,
    },
    "rainfall": {
        "label": "Rainfall", "unit": "mm", "color": "#4C5A6B",
        "decimals": 2, "min": 0.0, "max": 2000.0,
    },
}

LOCATIONS = {
    "Dubai": {"lat": 25.2048, "lon": 55.2708, "label": "Dubai, UAE"},
    "Abu Dhabi": {"lat": 24.4539, "lon": 54.3773, "label": "Abu Dhabi, UAE"},
    "Sharjah": {"lat": 25.3463, "lon": 55.4209, "label": "Sharjah, UAE"},
    "Ajman": {"lat": 25.4052, "lon": 55.5136, "label": "Ajman, UAE"},
    "Ras Al Khaimah": {"lat": 25.7895, "lon": 55.9432, "label": "Ras Al Khaimah, UAE"},
    "Fujairah": {"lat": 25.1288, "lon": 56.3265, "label": "Fujairah, UAE"},
    "Al Ain": {"lat": 24.2075, "lon": 55.7447, "label": "Al Ain, UAE"},
}

SEASONS = [
    {
        "name": "Winter", "months": [12, 1, 2], "label": "Dec–Feb",
        "color": "#2B6E8C",
        "description": "Mild days and cool nights. December to February is the main rainy period.",
    },
    {
        "name": "Spring", "months": [3, 4, 5], "label": "Mar–May",
        "color": "#6D8B74",
        "description": "Rapid warming and occasional dust events. Rain becomes rare by May.",
    },
    {
        "name": "Summer", "months": [6, 7, 8], "label": "Jun–Aug",
        "color": "#C8102E",
        "description": "The hottest period, with high heat stress and almost no rainfall.",
    },
    {
        "name": "Autumn", "months": [9, 10, 11], "label": "Sep–Nov",
        "color": "#B07A2A",
        "description": "September stays hot, then temperatures ease. Rain can return in November.",
    },
]

PLOT_FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif"
PLOT_CONFIG = {"displayModeBar": False, "responsive": True}
LOCATION_COLORS = ["#C8102E", "#2B6E8C", "#5E6E7E", "#B07A2A", "#6D8B74", "#8C5A7A", "#3F4A56"]

COLUMN_ALIASES = {
    "date": ["date", "day", "datetime", "timestamp", "time"],
    "temperature": [
        "temperature", "temp", "t2m", "air_temperature", "temperature_c",
        "temp_c", "temperature_degc",
    ],
    "humidity": [
        "humidity", "rh", "rh2m", "relative_humidity", "humidity_pct",
        "relative_humidity_pct",
    ],
    "rainfall": [
        "rainfall", "rain", "precipitation", "precip", "prcp",
        "prectotcorr", "rainfall_mm", "precipitation_mm",
    ],
}

PAGES = [
    "Overview",
    "Weather trends",
    "Location comparison",
    "Seasonal analysis",
    "Anomaly detection",
    "Correlation analysis",
    "Data management",
]


# ---------------------------------------------------------------------------
# Small shared utilities
# ---------------------------------------------------------------------------

class DataRetrievalError(Exception):
    """Raised when weather data cannot be retrieved or validated."""


def safe_slug(value):
    """Make a filesystem-friendly string from a location or label."""
    slug = re.sub(r"[^a-z0-9]+", "-", str(value).lower()).strip("-")
    return slug or "dataset"


def set_flash(kind, message):
    """Queue a message that is shown once after the next rerun."""
    st.session_state["_flash"] = (kind, message)


def show_flash():
    """Display and clear any queued flash message."""
    flash = st.session_state.pop("_flash", None)
    if not flash:
        return
    kind, message = flash
    getattr(st, kind, st.info)(message)


def fmt_number(value, decimals=1, unit=""):
    """Format a number, or return an em dash when it is missing."""
    try:
        if value is None or pd.isna(value):
            return "—"
        return f"{float(value):,.{decimals}f}{unit}"
    except (TypeError, ValueError):
        return "—"


def fmt_date(value):
    """Format a date or ISO string as '01 Jan 2024'."""
    if value is None or value == "":
        return "—"
    try:
        return pd.Timestamp(value).strftime("%d %b %Y")
    except (ValueError, TypeError):
        return str(value)


def fmt_month(value):
    """Format a pandas Period, Timestamp or ISO month as 'Jan 2024'."""
    if value is None or value == "":
        return "—"
    try:
        if isinstance(value, pd.Period):
            return value.strftime("%b %Y")
        return pd.Timestamp(value).strftime("%b %Y")
    except (ValueError, TypeError):
        return str(value)


def fmt_p_value(p_value):
    """Format a p-value for compact display."""
    if p_value is None or pd.isna(p_value):
        return "—"
    if p_value < 0.001:
        return "< 0.001"
    return f"{p_value:.3f}"


def source_badge_html(info):
    """Return an HTML badge that identifies where the active data came from."""
    badge = info.get("badge", "upload")
    labels = {
        "api": "NASA POWER API",
        "sample": "Illustrative sample",
        "upload": "Uploaded CSV",
    }
    text = labels.get(badge, "Dataset")
    return (
        f'<span class="mc-badge {html.escape(badge)}">'
        f'<span class="mc-dot"></span>{html.escape(text)}</span>'
    )


def active_data():
    """Return the dataframe and metadata currently stored in the session."""
    df = st.session_state.get("dataset")
    info = st.session_state.get("dataset_info", {})
    if df is None:
        df = pd.DataFrame(columns=CANONICAL_COLUMNS)
    return df, info


def dataset_version():
    """A changing key used to reset date-filter widgets when data changes."""
    return int(st.session_state.get("dataset_version", 0))


# ---------------------------------------------------------------------------
# NASA POWER API communication
# ---------------------------------------------------------------------------

def check_internet(timeout=4):
    """Quickly test whether the NASA POWER host can be reached."""
    try:
        response = requests.head(
            "https://power.larc.nasa.gov",
            timeout=timeout,
            headers={"User-Agent": "MicroClimate/1.0 (educational project)"},
        )
        return response.status_code < 500
    except requests.RequestException:
        return False


def _request_nasa_window(latitude, longitude, start_day, end_day):
    """Request one date window (at most about one year) from NASA POWER."""
    params = {
        "parameters": ",".join(NASA_PARAMETERS),
        "community": "AG",
        "latitude": latitude,
        "longitude": longitude,
        "start": start_day.strftime("%Y%m%d"),
        "end": end_day.strftime("%Y%m%d"),
        "format": "JSON",
        "time-standard": "LST",
    }
    headers = {"User-Agent": "MicroClimate/1.0 (educational project)"}

    last_error = None
    payload = None
    for attempt in range(2):
        try:
            response = requests.get(
                NASA_POWER_URL, params=params, headers=headers,
                timeout=REQUEST_TIMEOUT,
            )
            if response.status_code != 200:
                if response.status_code in (400, 404, 422):
                    raise DataRetrievalError(
                        f"NASA POWER rejected this request (HTTP {response.status_code}). "
                        "Check the coordinates and date range."
                    )
                if response.status_code == 429:
                    raise DataRetrievalError(
                        "NASA POWER is temporarily limiting requests (HTTP 429). "
                        "Wait a minute and try again."
                    )
                raise DataRetrievalError(
                    f"NASA POWER returned HTTP {response.status_code}. "
                    "Try again later."
                )
            payload = response.json()
            break
        except requests.exceptions.Timeout:
            last_error = DataRetrievalError(
                "The NASA POWER request timed out. Check your connection and try again."
            )
        except requests.exceptions.ConnectionError:
            last_error = DataRetrievalError(
                "Could not connect to NASA POWER. Check your internet connection, "
                "or use a saved or illustrative dataset offline."
            )
        except ValueError:
            last_error = DataRetrievalError(
                "NASA POWER returned a response that was not valid JSON."
            )
        if attempt == 0:
            time.sleep(1.5)

    if payload is None:
        raise last_error or DataRetrievalError("NASA POWER data could not be retrieved.")

    messages = payload.get("messages") or []
    if messages:
        raise DataRetrievalError(
            "NASA POWER reported a problem: " + "; ".join(str(m) for m in messages[:2])
        )

    parameters = (payload.get("properties") or {}).get("parameter") or {}
    if not parameters:
        raise DataRetrievalError(
            "NASA POWER returned no weather parameters for this request. "
            "Check the coordinates and date range."
        )

    fill_value = (payload.get("header") or {}).get("fill_value", -999.0)
    records = {}
    for api_name, column in API_TO_COLUMN.items():
        series = parameters.get(api_name)
        if not isinstance(series, dict) or not series:
            raise DataRetrievalError(
                f"NASA POWER did not return the {api_name} parameter for this request."
            )
        for day_key, raw_value in series.items():
            try:
                day = datetime.strptime(str(day_key), "%Y%m%d").date()
                value = float(raw_value)
            except (ValueError, TypeError):
                continue
            # NASA POWER uses a fill value (usually -999) for missing data.
            if value == float(fill_value) or value <= -900:
                value = np.nan
            records.setdefault(day, {})[column] = value

    if not records:
        raise DataRetrievalError("NASA POWER returned no usable daily records.")

    frame = pd.DataFrame(
        [{"date": day, **values} for day, values in records.items()]
    )
    return frame.sort_values("date").reset_index(drop=True)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def fetch_nasa_power(latitude, longitude, start_date, end_date):
    """
    Retrieve daily T2M, RH2M and PRECTOTCORR from NASA POWER.

    Long ranges are split into one-year windows so each request stays modest.
    Successful responses are cached for six hours.
    """
    start = pd.Timestamp(start_date).date()
    end = pd.Timestamp(end_date).date()

    windows = []
    cursor = start
    while cursor <= end:
        window_end = min(cursor + timedelta(days=CHUNK_DAYS - 1), end)
        windows.append((cursor, window_end))
        cursor = window_end + timedelta(days=1)

    frames = []
    for window_start, window_end in windows:
        frames.append(_request_nasa_window(latitude, longitude, window_start, window_end))

    if not frames:
        raise DataRetrievalError("The requested date range produced no API requests.")

    frame = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )
    for column in NUMERIC_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan

    if frame[NUMERIC_COLUMNS].dropna(how="all").empty:
        raise DataRetrievalError(
            "NASA POWER returned no valid observations for this location and period."
        )
    frame["date"] = pd.to_datetime(frame["date"])
    return frame[CANONICAL_COLUMNS]


# ---------------------------------------------------------------------------
# Cleaning, validation and activation
# ---------------------------------------------------------------------------

def prepare_dataframe(raw):
    """Convert raw input into the canonical date/temperature/humidity/rainfall frame."""
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=["date"])
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    return df[CANONICAL_COLUMNS].reset_index(drop=True)


def physical_reason(variable):
    """Explain which physical range a value failed."""
    if variable == "humidity":
        return "Humidity outside the physically possible range 0–100 %"
    if variable == "rainfall":
        return "Negative or implausibly large daily rainfall (must be 0–2000 mm)"
    return "Temperature outside the plausible range −60 to 60 °C"


def apply_physical_checks(df):
    """
    Set physically impossible values to missing and record them.

    Returns (clean_dataframe, list_of_invalid_records).
    """
    checked = df.copy()
    invalid = []
    for variable, meta in VAR_META.items():
        if variable not in checked.columns:
            continue
        mask = checked[variable].notna() & (
            (checked[variable] < meta["min"]) | (checked[variable] > meta["max"])
        )
        for index in checked.index[mask]:
            invalid.append({
                "date": pd.Timestamp(checked.at[index, "date"]).strftime("%Y-%m-%d"),
                "variable": variable,
                "value": float(checked.at[index, variable]),
                "reason": physical_reason(variable),
            })
        checked.loc[mask, variable] = np.nan
    invalid.sort(key=lambda item: (item["date"], item["variable"]))
    return checked, invalid


def activate_dataset(df, info):
    """Validate a dataset and make it the active dataset for the whole app."""
    if df is None or len(df) == 0:
        clean = pd.DataFrame(columns=CANONICAL_COLUMNS)
        invalid = []
    else:
        clean, invalid = apply_physical_checks(prepare_dataframe(df))

    details = dict(info or {})
    previous_errors = list(details.get("invalid_records") or [])
    details["invalid_records"] = invalid or previous_errors
    details["observations"] = int(len(clean))
    details.setdefault("location", "Dataset")
    details.setdefault("latitude", None)
    details.setdefault("longitude", None)
    details.setdefault("source", "Uploaded CSV")
    details.setdefault("badge", "upload")
    details.setdefault("illustrative", False)
    details.setdefault("retrieved_at", None)
    details.setdefault("notes", "")

    if len(clean):
        details["start"] = clean["date"].min().strftime("%Y-%m-%d")
        details["end"] = clean["date"].max().strftime("%Y-%m-%d")
    else:
        details.setdefault("start", "")
        details.setdefault("end", "")

    st.session_state["dataset"] = clean
    st.session_state["dataset_info"] = details
    st.session_state["dataset_version"] = dataset_version() + 1
    return details


# ---------------------------------------------------------------------------
# Illustrative sample data
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_sample_data():
    """Read the bundled illustrative sample CSV, or return None if unavailable."""
    if not SAMPLE_PATH.exists():
        return None
    try:
        return pd.read_csv(SAMPLE_PATH)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return None


def sample_locations():
    """List the locations available in the bundled illustrative sample."""
    raw = load_sample_data()
    if raw is None or "location" not in raw.columns:
        return []
    return sorted(raw["location"].dropna().astype(str).unique().tolist())


def get_sample_location(location_name):
    """Return sample rows and metadata for one location, or (None, None)."""
    raw = load_sample_data()
    if raw is None or "location" not in raw.columns:
        return None, None
    rows = raw[raw["location"].astype(str).str.lower() == str(location_name).lower()]
    if rows.empty:
        return None, None
    try:
        latitude = float(pd.to_numeric(rows["latitude"], errors="coerce").dropna().iloc[0])
        longitude = float(pd.to_numeric(rows["longitude"], errors="coerce").dropna().iloc[0])
    except (IndexError, KeyError, ValueError):
        latitude, longitude = None, None
    info = {
        "location": f"{location_name}, UAE",
        "latitude": latitude,
        "longitude": longitude,
        "source": "Illustrative sample",
        "badge": "sample",
        "illustrative": True,
        "retrieved_at": None,
        "notes": (
            "Bundled synthetic sample data for offline demonstration. "
            "These are not real observations."
        ),
    }
    return rows, info


def sample_for_location(location_name, start_date, end_date):
    """Return cleaned sample rows for a location trimmed to a date range."""
    rows, _ = get_sample_location(location_name)
    if rows is None:
        return None
    cleaned, _ = apply_physical_checks(prepare_dataframe(rows))
    mask = (cleaned["date"] >= pd.Timestamp(start_date)) & (
        cleaned["date"] <= pd.Timestamp(end_date)
    )
    trimmed = cleaned[mask].reset_index(drop=True)
    return trimmed if len(trimmed) else None


def ensure_active_dataset():
    """Load the illustrative Dubai sample on first launch so the app always works."""
    if "dataset" in st.session_state:
        return
    rows, info = get_sample_location("Dubai")
    if rows is not None:
        activate_dataset(rows, info)
        return
    activate_dataset(
        pd.DataFrame(columns=CANONICAL_COLUMNS),
        {
            "location": "No dataset",
            "source": "None",
            "badge": "upload",
            "notes": "No sample file was found and no dataset has been loaded yet.",
        },
    )


# ---------------------------------------------------------------------------
# Local saved datasets (offline support)
# ---------------------------------------------------------------------------

def export_frame(df, info):
    """Build a portable, self-describing CSV frame for viewing or download."""
    out = pd.DataFrame({
        "date": pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d"),
        "location": info.get("location", ""),
        "latitude": info.get("latitude"),
        "longitude": info.get("longitude"),
        "temperature": df["temperature"],
        "humidity": df["humidity"],
        "rainfall": df["rainfall"],
        "data_source": info.get("source", ""),
    })
    return out


def save_dataset_to_disk(df, info):
    """Save a CSV and JSON sidecar in the local saved_data folder."""
    SAVED_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:4]
    slug = safe_slug(f"{info.get('location', 'dataset')}-{info.get('start', '')}")[:55]
    csv_path = SAVED_DIR / f"{stamp}_{slug}.csv"
    meta_path = csv_path.with_suffix(".json")

    export_frame(df, info).to_csv(csv_path, index=False)
    meta = dict(info)
    meta["saved_at"] = datetime.now().isoformat(timespec="seconds")
    meta["csv_file"] = csv_path.name
    meta["meta_file"] = meta_path.name
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
    return csv_path


def list_saved_datasets():
    """Return metadata dictionaries for every valid local saved dataset."""
    if not SAVED_DIR.exists():
        return []
    datasets = []
    meta_files = sorted(
        SAVED_DIR.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True
    )
    for meta_path in meta_files:
        try:
            with open(meta_path, "r", encoding="utf-8") as handle:
                meta = json.load(handle)
            csv_name = meta.get("csv_file") or meta_path.with_suffix(".csv").name
            csv_path = SAVED_DIR / csv_name
            if not csv_path.exists():
                continue
            meta["_csv_path"] = str(csv_path)
            meta["_meta_path"] = str(meta_path)
            datasets.append(meta)
        except (OSError, json.JSONDecodeError):
            continue
    return datasets


def read_saved_dataset(meta):
    """Load one saved dataset. Returns (dataframe, info) or (None, None)."""
    try:
        raw = pd.read_csv(meta["_csv_path"])
        frame = prepare_dataframe(raw)
    except (OSError, KeyError, ValueError, pd.errors.ParserError):
        return None, None
    info = {key: value for key, value in meta.items() if not key.startswith("_")}
    info["source"] = f"{info.get('source', 'Saved dataset')} (saved copy)"
    return frame, info


def find_saved_dataset_for(location_name, start_date, end_date):
    """Find the newest saved dataset for a location and trim it to a date range."""
    target = str(location_name).strip().lower()
    for meta in list_saved_datasets():
        stored = str(meta.get("location", "")).strip().lower()
        if not stored.startswith(target):
            continue
        frame, info = read_saved_dataset(meta)
        if frame is None or frame.empty:
            continue
        mask = (frame["date"] >= pd.Timestamp(start_date)) & (
            frame["date"] <= pd.Timestamp(end_date)
        )
        trimmed = frame[mask].reset_index(drop=True)
        if len(trimmed) >= 7:
            return trimmed, info
    return None, None


# ---------------------------------------------------------------------------
# CSV upload validation
# ---------------------------------------------------------------------------

def normalise_header(value):
    """Normalise a CSV header for flexible column matching."""
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def find_column_mapping(columns):
    """Map required logical columns to the user's actual CSV column names."""
    lookup = {normalise_header(column): column for column in columns}
    mapping = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in lookup:
                mapping[canonical] = lookup[alias]
                break
    missing = [column for column in CANONICAL_COLUMNS if column not in mapping]
    return mapping, missing


def validate_uploaded_dataframe(raw):
    """
    Validate and clean a user CSV.

    Returns (clean_dataframe, report). The report lists every problem found;
    physically impossible values are converted to missing and recorded.
    """
    report = {
        "rows": int(len(raw)),
        "bad_dates": 0,
        "duplicates": 0,
        "empty_rows": 0,
        "non_numeric": {},
        "missing_values": {},
        "invalid_records": [],
        "detected_columns": {},
    }
    mapping, missing = find_column_mapping(raw.columns)
    report["detected_columns"] = {
        key: str(value) for key, value in mapping.items()
    }
    if missing:
        report["fatal"] = (
            "Missing required column(s): "
            + ", ".join(missing)
            + ". Required concepts: date, temperature, humidity, rainfall."
        )
        return None, report

    renamed = raw.rename(columns={value: key for key, value in mapping.items()})
    parsed_dates = pd.to_datetime(renamed["date"], errors="coerce")
    report["bad_dates"] = int(parsed_dates.isna().sum())
    renamed["date"] = parsed_dates

    for column in NUMERIC_COLUMNS:
        original_not_null = int(renamed[column].notna().sum())
        numeric = pd.to_numeric(renamed[column], errors="coerce")
        bad_values = original_not_null - int(numeric.notna().sum())
        if bad_values > 0:
            report["non_numeric"][column] = bad_values
        renamed[column] = numeric

    before = len(renamed)
    renamed = renamed.dropna(subset=["date"]).sort_values("date")
    report["empty_rows"] = int(
        renamed[NUMERIC_COLUMNS].isna().all(axis=1).sum()
    )
    renamed = renamed.dropna(subset=NUMERIC_COLUMNS, how="all")
    report["duplicates"] = int(renamed.duplicated(subset=["date"], keep="last").sum())
    renamed = renamed.drop_duplicates(subset=["date"], keep="last")

    clean, invalid = apply_physical_checks(
        renamed[CANONICAL_COLUMNS].reset_index(drop=True)
    )
    still_empty = clean[NUMERIC_COLUMNS].isna().all(axis=1)
    if still_empty.any():
        report["empty_rows"] += int(still_empty.sum())
        clean = clean[~still_empty].reset_index(drop=True)
    report["invalid_records"] = invalid
    report["valid_rows"] = int(len(clean))
    report["missing_values"] = {
        column: int(clean[column].isna().sum()) for column in NUMERIC_COLUMNS
    }

    # Optional descriptive columns that improve labels and metadata.
    original_lookup = {normalise_header(column): column for column in raw.columns}
    if "location" in original_lookup:
        values = raw[original_lookup["location"]].dropna().astype(str).str.strip()
        values = values[values != ""]
        if len(values):
            report["suggested_location"] = values.mode().iloc[0]
    for key, alias in (("latitude", "latitude"), ("longitude", "longitude")):
        if alias in original_lookup:
            numeric = pd.to_numeric(raw[original_lookup[alias]], errors="coerce").dropna()
            if len(numeric):
                report[key] = float(numeric.iloc[0])

    if before != len(clean):
        report["rows_removed"] = int(before - len(clean))
    return clean, report


def template_csv_bytes():
    """A tiny valid CSV users can download and adapt."""
    template = pd.DataFrame({
        "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "location": ["Example City"] * 3,
        "latitude": [24.45, 24.45, 24.45],
        "longitude": [54.37, 54.37, 54.37],
        "temperature": [21.4, 22.0, 21.2],
        "humidity": [62.0, 58.5, 66.1],
        "rainfall": [0.0, 0.4, 0.0],
    })
    return template.to_csv(index=False).encode("utf-8")


def processed_csv_bytes(df, info):
    """CSV bytes for downloading the active cleaned dataset."""
    return export_frame(df, info).to_csv(index=False).encode("utf-8")


# ---------------------------------------------------------------------------
# Visual design
# ---------------------------------------------------------------------------

STYLES = """
:root {
    --mc-red: #C8102E;
    --mc-red-dark: #A30D26;
    --mc-red-soft: #FBEFF1;
    --mc-ink: #161A1F;
    --mc-body: #333B45;
    --mc-muted: #66707C;
    --mc-line: #E3E6EA;
    --mc-workspace: #F4F5F7;
    --mc-card: #FFFFFF;
}
html, body, [class*="css"] {
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
}
.stApp { background: var(--mc-workspace); }
[data-testid="stHeader"] { background: transparent; }
#MainMenu { visibility: hidden; }
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"] {
    display: none !important;
}
footer { visibility: hidden; }
.block-container {
    max-width: 1220px;
    padding-top: 2.4rem;
    padding-bottom: 4rem;
}
[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid var(--mc-line);
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.6rem; }
h1, h2, h3, h4 { color: var(--mc-ink); letter-spacing: -0.02em; }
p, li, label { color: var(--mc-body); }
a { color: var(--mc-red); }

/* Sidebar brand and navigation */
.mc-brand { display: flex; align-items: center; gap: 10px; padding: 0 0.25rem 0.4rem; }
.mc-brand-mark {
    width: 30px; height: 30px; border-radius: 7px;
    background: var(--mc-red); color: #FFFFFF;
    display: grid; place-items: center;
    font-weight: 800; font-size: 0.95rem; letter-spacing: -0.03em;
}
.mc-brand-name {
    font-size: 1.04rem; font-weight: 800; color: var(--mc-ink);
    line-height: 1.15; letter-spacing: -0.02em;
}
.mc-brand-tag {
    font-size: 0.64rem; letter-spacing: 0.09em; text-transform: uppercase;
    color: #8A929C; font-weight: 600;
}
.mc-sidebar-label {
    font-size: 0.63rem; letter-spacing: 0.13em; text-transform: uppercase;
    color: #98A0AA; font-weight: 700; margin: 1.05rem 0 0.35rem;
}
.mc-sidebar-divider { height: 1px; background: var(--mc-line); margin: 0.9rem 0; }
.mc-sidebar-foot {
    margin-top: 1.2rem; font-size: 0.68rem; line-height: 1.55;
    color: #98A0AA;
}
[data-testid="stSidebar"] div[role="radiogroup"] { gap: 0.1rem; }
[data-testid="stSidebar"] div[role="radiogroup"] > label {
    padding: 0.5rem 0.6rem;
    border-radius: 8px;
    width: 100%;
    transition: background-color 120ms ease;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:hover { background: #F5F6F8; }
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: var(--mc-red-soft);
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
    color: var(--mc-red-dark); font-weight: 650;
}
[data-testid="stSidebar"] div[role="radiogroup"] label p { font-size: 0.88rem; }

.mc-dataset-card {
    border: 1px solid var(--mc-line); border-radius: 10px;
    padding: 0.8rem 0.85rem; background: #FCFCFD;
}
.mc-dataset-loc {
    font-weight: 700; color: var(--mc-ink); font-size: 0.88rem;
    margin-top: 0.45rem; line-height: 1.3;
}
.mc-dataset-meta { color: var(--mc-muted); font-size: 0.74rem; line-height: 1.5; }

/* Page headers */
.mc-page-head { margin-bottom: 1.1rem; }
.mc-eyebrow {
    display: flex; align-items: center; gap: 0.5rem;
    text-transform: uppercase; letter-spacing: 0.14em;
    font-size: 0.64rem; font-weight: 750; color: var(--mc-red);
}
.mc-eyebrow::before {
    content: ""; width: 18px; height: 2px;
    background: var(--mc-red); display: inline-block;
}
.mc-page-title {
    font-size: 2rem; font-weight: 750; color: var(--mc-ink);
    margin: 0.35rem 0 0.3rem; line-height: 1.15;
}
.mc-page-sub { color: var(--mc-muted); font-size: 0.93rem; max-width: 800px; line-height: 1.5; }
.mc-rule { height: 1px; background: var(--mc-line); margin: 1.2rem 0; }

/* Context strip */
.mc-context {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
    background: var(--mc-card); border: 1px solid var(--mc-line);
    border-radius: 12px; overflow: hidden; margin-bottom: 1.1rem;
}
.mc-context-cell { padding: 0.8rem 1rem; border-right: 1px solid var(--mc-line); min-width: 0; }
.mc-context-cell:last-child { border-right: none; }
.mc-context-label {
    display: block; font-size: 0.63rem; text-transform: uppercase;
    letter-spacing: 0.09em; color: #98A0AA; font-weight: 700; margin-bottom: 0.25rem;
}
.mc-context-value {
    font-size: 0.88rem; font-weight: 600; color: var(--mc-ink);
    overflow-wrap: anywhere; line-height: 1.35;
}
@media (max-width: 900px) {
    .mc-context { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .mc-context-cell:nth-child(2) { border-right: none; }
    .mc-context-cell:nth-child(-n+2) { border-bottom: 1px solid var(--mc-line); }
}

/* Statistic cards */
.mc-stat {
    background: var(--mc-card); border: 1px solid var(--mc-line);
    border-top: 3px solid #DDE1E6; border-radius: 10px;
    padding: 0.95rem 1rem 0.85rem; min-height: 112px;
}
.mc-stat.accent { border-top-color: var(--mc-red); }
.mc-stat-label {
    font-size: 0.63rem; text-transform: uppercase; letter-spacing: 0.09em;
    color: #7B848F; font-weight: 700; line-height: 1.3;
}
.mc-stat-value {
    font-size: 1.5rem; font-weight: 750; color: var(--mc-ink);
    margin-top: 0.45rem; line-height: 1.1;
}
.mc-stat-note { font-size: 0.72rem; color: #8A929C; margin-top: 0.4rem; line-height: 1.35; }

/* Badges */
.mc-badge {
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 0.64rem; font-weight: 700; letter-spacing: 0.05em;
    text-transform: uppercase; padding: 3px 8px; border-radius: 999px;
    border: 1px solid transparent; line-height: 1.3;
}
.mc-badge.api { background: #EAF4EC; color: #256B39; border-color: #CBE7D2; }
.mc-badge.sample { background: #FFF4E5; color: #8A5300; border-color: #F3DCB8; }
.mc-badge.upload { background: #EEF2FA; color: #334B7D; border-color: #D6DFF2; }
.mc-dot { width: 6px; height: 6px; border-radius: 50%; background: currentColor; }

/* Charts and panels */
.mc-chart-title { font-size: 0.94rem; font-weight: 700; color: var(--mc-ink); margin: 0.1rem 0 0.05rem; }
.mc-chart-sub { font-size: 0.75rem; color: #8A929C; margin-bottom: 0.3rem; line-height: 1.4; }
.mc-panel {
    background: var(--mc-card); border: 1px solid var(--mc-line);
    border-radius: 12px; padding: 1rem 1.15rem;
}
.mc-panel-title { font-weight: 700; color: var(--mc-ink); font-size: 0.94rem; margin-bottom: 0.45rem; }
.mc-insights { margin: 0; padding-left: 1.1rem; }
.mc-insights li { margin: 0.45rem 0; color: var(--mc-body); font-size: 0.87rem; line-height: 1.55; }
.mc-insights li::marker { color: var(--mc-red); }
.mc-note { color: var(--mc-muted); font-size: 0.77rem; line-height: 1.55; }
.mc-callout {
    border: 1px solid var(--mc-line); border-left: 3px solid var(--mc-red);
    border-radius: 8px; padding: 0.8rem 1rem; background: var(--mc-card);
    font-size: 0.86rem; color: var(--mc-body); line-height: 1.55;
}
.mc-callout strong { color: var(--mc-ink); }
.mc-empty {
    background: var(--mc-card); border: 1px dashed #D7DBE0;
    border-radius: 12px; padding: 1.5rem; color: var(--mc-muted);
    font-size: 0.9rem; text-align: center; line-height: 1.6;
}
.mc-tag {
    display: inline-block; font-size: 0.63rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.07em;
    color: var(--mc-red-dark); background: var(--mc-red-soft);
    border-radius: 4px; padding: 2px 6px; margin-bottom: 0.35rem;
}

/* Native component polish */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--mc-card);
    border: 1px solid var(--mc-line) !important;
    border-radius: 12px;
}
div[data-testid="stVerticalBlockBorderWrapper"] > div { padding: 0.45rem 0.55rem; }
div[data-testid="stDataFrame"] { border: 1px solid var(--mc-line); border-radius: 10px; overflow: hidden; }
[data-testid="stAlert"] { border-radius: 10px; }
[data-testid="stExpander"] { border: 1px solid var(--mc-line); border-radius: 10px; background: var(--mc-card); }
.stTabs [data-baseweb="tab-list"] { gap: 0.2rem; border-bottom: 1px solid var(--mc-line); }
.stTabs [data-baseweb="tab"] { font-weight: 600; color: #6B7480; padding: 0.55rem 0.8rem; }
.stTabs [aria-selected="true"] { color: var(--mc-red) !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--mc-red); }
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
    border-radius: 8px; font-weight: 600;
}
div[data-testid="stBaseButton-primary"], .stFormSubmitButton > button[kind="primary"] {
    background: var(--mc-red) !important;
    border-color: var(--mc-red) !important;
    color: #FFFFFF !important;
}
div[data-testid="stBaseButton-primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {
    background: var(--mc-red-dark) !important;
    border-color: var(--mc-red-dark) !important;
}
.stDownloadButton button {
    background: var(--mc-red) !important;
    border-color: var(--mc-red) !important;
    color: #FFFFFF !important;
}
.stDownloadButton button:hover {
    background: var(--mc-red-dark) !important;
    border-color: var(--mc-red-dark) !important;
}
"""


def inject_styles():
    """Add the application stylesheet once per page render."""
    st.markdown(f"<style>{STYLES}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Reusable interface pieces
# ---------------------------------------------------------------------------

def page_header(eyebrow, title, subtitle):
    """Render the standard page header and show any queued flash message."""
    st.markdown(
        textwrap.dedent(f"""\
            <div class="mc-page-head">
                <div class="mc-eyebrow">{html.escape(eyebrow)}</div>
                <div class="mc-page-title">{html.escape(title)}</div>
                <div class="mc-page-sub">{html.escape(subtitle)}</div>
            </div>
        """),
        unsafe_allow_html=True,
    )
    show_flash()


def stat_card_html(label, value, note="", accent=False):
    """Return HTML for one statistic card."""
    css_class = "mc-stat accent" if accent else "mc-stat"
    return (
        f'<div class="{css_class}">'
        f'<div class="mc-stat-label">{html.escape(str(label))}</div>'
        f'<div class="mc-stat-value">{html.escape(str(value))}</div>'
        f'<div class="mc-stat-note">{html.escape(str(note))}</div>'
        f"</div>"
    )


def render_stat_cards(cards, accent_first=True):
    """
    Render a row of statistic cards.

    `cards` is a list of (label, value, note) tuples.
    """
    if not cards:
        return
    columns = st.columns(len(cards), gap="small")
    for index, (column, card) in enumerate(zip(columns, cards)):
        label, value, note = card
        column.markdown(
            stat_card_html(label, value, note, accent=accent_first and index == 0),
            unsafe_allow_html=True,
        )


def context_strip(items):
    """Render a horizontal metadata strip. Values may contain trusted HTML."""
    cells = "".join(
        '<div class="mc-context-cell">'
        f'<span class="mc-context-label">{html.escape(str(label))}</span>'
        f'<span class="mc-context-value">{value}</span>'
        "</div>"
        for label, value in items
    )
    st.markdown(f'<div class="mc-context">{cells}</div>', unsafe_allow_html=True)


def dataset_context_items(info):
    """Four standard context cells for the active dataset."""
    observations = int(info.get("observations", 0))
    return [
        ("Location", html.escape(str(info.get("location", "—")))),
        ("Period", f"{fmt_date(info.get('start'))} – {fmt_date(info.get('end'))}"),
        ("Source", source_badge_html(info)),
        ("Observations", f"{observations:,} daily records"),
    ]


def chart_heading(title, subtitle=""):
    """Small heading placed inside a chart card."""
    html_text = f'<div class="mc-chart-title">{html.escape(title)}</div>'
    if subtitle:
        html_text += f'<div class="mc-chart-sub">{html.escape(subtitle)}</div>'
    st.markdown(html_text, unsafe_allow_html=True)


def insight_panel(title, items):
    """Render a bulleted panel of automatically generated insights."""
    bullets = "".join(f"<li>{html.escape(item)}</li>" for item in items)
    st.markdown(
        f'<div class="mc-panel"><div class="mc-panel-title">{html.escape(title)}</div>'
        f'<ul class="mc-insights">{bullets}</ul></div>',
        unsafe_allow_html=True,
    )


def render_empty_state(message=None):
    """Show a friendly message when the active dataset is empty."""
    if message is None:
        message = (
            "No active dataset. Open <strong>Data management</strong> to retrieve "
            "NASA POWER data, upload a CSV, or load the illustrative sample."
        )
    st.markdown(f'<div class="mc-empty">{message}</div>', unsafe_allow_html=True)


def quality_text(df, info):
    """Describe missing values and excluded physical errors for the active data."""
    if df is None or df.empty:
        return "No observations available."
    parts = []
    for column in NUMERIC_COLUMNS:
        missing = int(df[column].isna().sum())
        if missing:
            parts.append(f"{VAR_META[column]['label'].lower()} {missing}")
    if parts:
        text = "Missing values: " + " · ".join(parts) + "."
    else:
        text = "No missing values detected."
    errors = info.get("invalid_records") or []
    if errors:
        text += f" {len(errors)} physically impossible value(s) were excluded."
    return text


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def core_stats(df):
    """Calculate the headline statistics used across the dashboard."""
    result = {
        "observations": int(len(df)),
        "temp_mean": None, "temp_max": None, "temp_max_date": None,
        "temp_min": None, "temp_min_date": None, "temp_valid": 0,
        "hum_mean": None, "hum_max": None, "hum_min": None, "hum_valid": 0,
        "rain_total": None, "rain_missing": 0, "rain_wet_days": 0,
        "rain_max": None, "rain_max_date": None, "rain_valid": 0,
        "hot_month": None, "hot_month_temp": None,
        "cold_month": None, "cold_month_temp": None,
        "wet_month": None, "wet_month_total": None,
        "missing": {column: int(df[column].isna().sum()) for column in NUMERIC_COLUMNS},
    }
    if df.empty:
        return result

    temperature = df[["date", "temperature"]].dropna()
    if len(temperature):
        result["temp_valid"] = int(len(temperature))
        result["temp_mean"] = float(temperature["temperature"].mean())
        result["temp_max"] = float(temperature["temperature"].max())
        result["temp_max_date"] = temperature.loc[
            temperature["temperature"].idxmax(), "date"
        ]
        result["temp_min"] = float(temperature["temperature"].min())
        result["temp_min_date"] = temperature.loc[
            temperature["temperature"].idxmin(), "date"
        ]

    humidity = df[["date", "humidity"]].dropna()
    if len(humidity):
        result["hum_valid"] = int(len(humidity))
        result["hum_mean"] = float(humidity["humidity"].mean())
        result["hum_max"] = float(humidity["humidity"].max())
        result["hum_min"] = float(humidity["humidity"].min())

    rainfall = df[["date", "rainfall"]].dropna()
    result["rain_missing"] = int(df["rainfall"].isna().sum())
    if len(rainfall):
        result["rain_valid"] = int(len(rainfall))
        result["rain_total"] = float(rainfall["rainfall"].sum())
        result["rain_wet_days"] = int((rainfall["rainfall"] >= 0.1).sum())
        result["rain_max"] = float(rainfall["rainfall"].max())
        result["rain_max_date"] = rainfall.loc[
            rainfall["rainfall"].idxmax(), "date"
        ]

    if len(temperature):
        monthly = temperature.groupby(
            temperature["date"].dt.to_period("M")
        )["temperature"].agg(["mean", "count"])
        qualified = monthly[monthly["count"] >= 10]
        if qualified.empty:
            qualified = monthly
        hot_period = qualified["mean"].idxmax()
        cold_period = qualified["mean"].idxmin()
        result["hot_month"] = hot_period.strftime("%b %Y")
        result["hot_month_temp"] = float(qualified.loc[hot_period, "mean"])
        result["cold_month"] = cold_period.strftime("%b %Y")
        result["cold_month_temp"] = float(qualified.loc[cold_period, "mean"])

    if len(rainfall):
        monthly_rain = rainfall.groupby(
            rainfall["date"].dt.to_period("M")
        )["rainfall"].sum(min_count=1)
        monthly_rain = monthly_rain.dropna()
        if len(monthly_rain):
            wet_period = monthly_rain.idxmax()
            result["wet_month"] = wet_period.strftime("%b %Y")
            result["wet_month_total"] = float(monthly_rain.loc[wet_period])

    return result


def monthly_series(df, variable, how="mean"):
    """
    Aggregate a variable by calendar month.

    `how` is 'mean' for temperature/humidity or 'sum' for rainfall totals.
    Months with no valid values are omitted rather than treated as zero.
    """
    subset = df[["date", variable]].dropna()
    if subset.empty:
        return pd.DataFrame(columns=["month", "value", "count"])
    subset = subset.assign(
        month=subset["date"].dt.to_period("M").dt.to_timestamp()
    )
    grouped = subset.groupby("month")[variable]
    if how == "sum":
        values = grouped.sum(min_count=1)
    else:
        values = grouped.mean()
    counts = grouped.count()
    return pd.DataFrame({
        "month": values.index,
        "value": values.to_numpy(),
        "count": counts.to_numpy(),
    }).reset_index(drop=True)


def correlation_summary(df, first, second):
    """Pearson and Spearman statistics for complete pairs of two variables."""
    subset = df[[first, second]].dropna()
    count = len(subset)
    if count < 3:
        return None
    if subset[first].nunique() < 2 or subset[second].nunique() < 2:
        return None
    try:
        pearson_r, pearson_p = scipy_stats.pearsonr(subset[first], subset[second])
        spearman_r, spearman_p = scipy_stats.spearmanr(subset[first], subset[second])
    except ValueError:
        return None
    return {
        "n": int(count),
        "r": float(pearson_r),
        "p": float(pearson_p),
        "rho": float(spearman_r),
        "p_rho": float(spearman_p),
        "data": subset,
    }


def strength_word(r_value):
    """Describe the strength of a correlation coefficient in plain language."""
    magnitude = abs(r_value)
    if magnitude < 0.2:
        return "very weak"
    if magnitude < 0.4:
        return "weak"
    if magnitude < 0.6:
        return "moderate"
    if magnitude < 0.8:
        return "strong"
    return "very strong"


def relationship_interpretation(first, second, summary):
    """Explain a correlation result in accessible language."""
    r_value = summary["r"]
    p_value = summary["p"]
    direction = "positive" if r_value >= 0 else "negative"
    strength = strength_word(r_value)
    first_label = VAR_META[first]["label"].lower()
    second_label = VAR_META[second]["label"].lower()

    text = (
        f"Pearson's r = {r_value:+.2f} indicates a {strength} "
        f"{direction} linear association between daily {first_label} and "
        f"{second_label} ({summary['n']:,} paired days)."
    )
    if p_value < 0.05:
        text += " The estimated association is statistically significant at the 5% level,"
        text += " which means it is unlikely to be explained by random sampling alone."
    else:
        text += " The association is not statistically significant at the 5% level,"
        text += " so it could plausibly arise from random variation."

    if first == "temperature" and second == "humidity":
        if r_value <= -0.15:
            text += " Warmer days in this dataset tend to be less humid, while cooler days tend to be more humid."
        elif r_value >= 0.15:
            text += " Warmer days in this dataset tend to be more humid."
        else:
            text += " Temperature and humidity show little consistent day-to-day association here."
    elif first == "temperature" and second == "rainfall":
        text += (
            " Rainfall is zero on most dry days, so this coefficient mainly reflects"
            " whether rainy days were warmer or cooler than usual. It does not show"
            " that temperature causes rain."
        )
    return text


def provenance_note(info):
    """Explain how trustworthy and how 'direct' the active data are."""
    badge = info.get("badge")
    if badge == "api":
        return (
            "NASA POWER daily values are gridded meteorological estimates for the "
            "selected coordinates (MERRA-2 based), not direct measurements from a "
            "weather station. They are best used for regional patterns and trends."
        )
    if badge == "sample":
        return (
            "This is an illustrative synthetic dataset created for this project. "
            "It is not real weather data and must not be presented as observations."
        )
    return (
        "This dataset was supplied by the user. MicroClimate checks column types and "
        "physically possible ranges, but it cannot verify measurement accuracy."
    )


def generate_insights(df, info):
    """Generate short, data-driven observations without hardcoded results."""
    stats = core_stats(df)
    insights = []

    if stats["temp_mean"] is not None:
        sentence = (
            f"Daily mean temperature averaged {fmt_number(stats['temp_mean'], 1, ' °C')}"
            " in this dataset."
        )
        if stats["hot_month"] and stats["cold_month"]:
            sentence += (
                f" {stats['hot_month']} was the warmest month "
                f"({fmt_number(stats['hot_month_temp'], 1, ' °C')} average) and "
                f"{stats['cold_month']} the coolest "
                f"({fmt_number(stats['cold_month_temp'], 1, ' °C')})."
            )
        insights.append(sentence)

    if stats["hum_mean"] is not None:
        insights.append(
            f"Relative humidity averaged {fmt_number(stats['hum_mean'], 1, ' %')}, "
            f"ranging from {fmt_number(stats['hum_min'], 1, ' %')} to "
            f"{fmt_number(stats['hum_max'], 1, ' %')}."
        )

    if stats["rain_total"] is not None:
        wet_share = 100.0 * stats["rain_wet_days"] / max(stats["rain_valid"], 1)
        sentence = (
            f"Recorded rainfall totalled {fmt_number(stats['rain_total'], 1, ' mm')} "
            f"across {stats['rain_wet_days']} rainy day(s) of at least 0.1 mm "
            f"({wet_share:.1f}% of days with valid rainfall)."
        )
        if stats["wet_month"]:
            sentence += (
                f" {stats['wet_month']} was the wettest month at "
                f"{fmt_number(stats['wet_month_total'], 1, ' mm')}."
            )
        if stats["rain_missing"]:
            sentence += (
                f" {stats['rain_missing']} rainfall observation(s) are missing and "
                "are excluded rather than counted as zero."
            )
        insights.append(sentence)

    relationship = correlation_summary(df, "temperature", "humidity")
    if relationship is not None:
        r_value = relationship["r"]
        if r_value <= -0.15:
            tendency = "drier"
        elif r_value >= 0.15:
            tendency = "more humid"
        else:
            tendency = "neither consistently drier nor more humid"
        insights.append(
            f"Temperature and humidity show a {strength_word(r_value)} "
            f"({'positive' if r_value >= 0 else 'negative'}) association "
            f"(r = {r_value:.2f}, n = {relationship['n']:,}). Warmer days in this "
            f"dataset tend to be {tendency}. Correlation is not proof of causation."
        )

    errors = info.get("invalid_records") or []
    if errors:
        example = errors[0]
        insights.append(
            f"{len(errors)} physically impossible value(s) were excluded at load time "
            f"— for example, {VAR_META[example['variable']]['label'].lower()} of "
            f"{fmt_number(example['value'], 1)} on {fmt_date(example['date'])}."
        )

    if df[NUMERIC_COLUMNS].isna().any().any():
        insights.append(
            "Missing observations are excluded from each calculation. In particular, "
            "a missing rainfall day is never treated as 0 mm."
        )

    if info.get("illustrative"):
        insights.append(
            "This dataset is an illustrative sample, not real weather observations. "
            "Retrieve NASA POWER data from Data management for a real analysis."
        )

    return insights


def build_summary_text(df, info):
    """Create a downloadable plain-text report for the active dataset."""
    stats = core_stats(df)
    lines = [
        "MICROCLIMATE — CLIMATE ANALYSIS SUMMARY",
        "=" * 48,
        f"Generated:            {datetime.now().strftime('%d %b %Y, %H:%M')}",
        f"Location:             {info.get('location', '—')}",
        f"Coordinates:          {fmt_coords(info.get('latitude'), info.get('longitude'))}",
        f"Period:               {fmt_date(info.get('start'))} to {fmt_date(info.get('end'))}",
        f"Source:               {info.get('source', '—')}",
        f"Observations:         {stats['observations']:,} daily records",
        f"Illustrative data:    {'YES — not real observations' if info.get('illustrative') else 'No'}",
        "",
        "SUMMARY STATISTICS",
        "-" * 48,
        f"Average temperature:  {fmt_number(stats['temp_mean'], 1, ' °C')} "
        f"({stats['temp_valid']:,} valid readings)",
        f"Highest temperature:  {fmt_number(stats['temp_max'], 1, ' °C')} "
        f"on {fmt_date(stats['temp_max_date'])}",
        f"Lowest temperature:   {fmt_number(stats['temp_min'], 1, ' °C')} "
        f"on {fmt_date(stats['temp_min_date'])}",
        f"Average humidity:     {fmt_number(stats['hum_mean'], 1, ' %')}",
        f"Total rainfall:       {fmt_number(stats['rain_total'], 1, ' mm')} "
        f"({stats['rain_missing']} missing rainfall day(s) excluded)",
        f"Hottest month:        {stats['hot_month'] or '—'} "
        f"({fmt_number(stats['hot_month_temp'], 1, ' °C')} average)",
        f"Coldest month:        {stats['cold_month'] or '—'} "
        f"({fmt_number(stats['cold_month_temp'], 1, ' °C')} average)",
        f"Wettest month:        {stats['wet_month'] or '—'} "
        f"({fmt_number(stats['wet_month_total'], 1, ' mm')})",
        "",
        "DATA QUALITY",
        "-" * 48,
        quality_text(df, info),
        "",
        "AUTOMATIC INSIGHTS",
        "-" * 48,
    ]
    insights = generate_insights(df, info)
    for index, insight in enumerate(insights, start=1):
        lines.append(f"{index}. {insight}")
    lines.extend([
        "",
        "NOTES",
        "-" * 48,
        provenance_note(info),
        "Missing values are excluded from calculations; missing rainfall is never 0.",
        "Seasons use meteorological month groupings (Dec–Feb, Mar–May, Jun–Aug, Sep–Nov).",
    ])
    return "\n".join(lines)


def fmt_coords(latitude, longitude):
    """Format coordinates for display."""
    try:
        if latitude is None or longitude is None:
            return "Not specified"
        return f"{float(latitude):.4f}, {float(longitude):.4f}"
    except (TypeError, ValueError):
        return "Not specified"


# ---------------------------------------------------------------------------
# Chart styling
# ---------------------------------------------------------------------------

def style_figure(fig, height=400, x_title="", y_title="", show_legend=False, hovermode="x unified"):
    """Apply a consistent, restrained visual style to every Plotly chart."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=8, r=8, t=26, b=8),
        font=dict(family=PLOT_FONT, size=12, color="#3A424C"),
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        showlegend=show_legend,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
            bgcolor="rgba(0,0,0,0)", font=dict(size=11),
        ),
        hovermode=hovermode,
        hoverlabel=dict(
            bgcolor="#FFFFFF", bordercolor="#D9DDE2",
            font=dict(family=PLOT_FONT, size=12, color="#1F2933"),
        ),
        bargap=0.25,
    )
    fig.update_xaxes(
        showgrid=False, showline=True, linecolor="#E1E4E8",
        ticks="outside", tickcolor="#E1E4E8", tickfont=dict(size=11),
        title_text=x_title, title_font=dict(size=11, color="#78818C"),
        automargin=True,
    )
    fig.update_yaxes(
        showgrid=True, gridcolor="#EEF0F3", zeroline=False,
        tickfont=dict(size=11), title_text=y_title,
        title_font=dict(size=11, color="#78818C"), automargin=True,
    )
    return fig


def unpack_date_range(picked):
    """Convert a Streamlit date_input value into a (start, end) pair."""
    if isinstance(picked, (tuple, list)):
        if len(picked) != 2:
            return None, None
        return picked[0], picked[1]
    return picked, picked


# ---------------------------------------------------------------------------
# PAGE 1 — Overview
# ---------------------------------------------------------------------------

def page_overview():
    page_header(
        "Microclimate / Overview",
        "Climate overview",
        "A concise summary of the active dataset, with automatically generated "
        "observations about temperature, humidity and rainfall.",
    )
    df, info = active_data()
    if df.empty:
        render_empty_state()
        st.caption(provenance_note(info))
        return

    stats = core_stats(df)
    context_strip(dataset_context_items(info))

    rainfall_note = "sum of daily observations"
    if stats["rain_missing"]:
        rainfall_note = f"{stats['rain_missing']} missing day(s) excluded"

    render_stat_cards([
        (
            "Average temperature",
            fmt_number(stats["temp_mean"], 1, " °C"),
            f"{stats['temp_valid']:,} valid readings",
        ),
        (
            "Average humidity",
            fmt_number(stats["hum_mean"], 1, " %"),
            f"{stats['hum_valid']:,} valid readings",
        ),
        (
            "Total rainfall",
            fmt_number(stats["rain_total"], 1, " mm"),
            rainfall_note,
        ),
        (
            "Wettest month",
            stats["wet_month"] or "—",
            f"{fmt_number(stats['wet_month_total'], 1, ' mm')} total",
        ),
    ])

    st.markdown('<div style="height:0.55rem;"></div>', unsafe_allow_html=True)

    render_stat_cards([
        (
            "Highest temperature",
            fmt_number(stats["temp_max"], 1, " °C"),
            f"on {fmt_date(stats['temp_max_date'])}",
        ),
        (
            "Lowest temperature",
            fmt_number(stats["temp_min"], 1, " °C"),
            f"on {fmt_date(stats['temp_min_date'])}",
        ),
        (
            "Hottest month",
            stats["hot_month"] or "—",
            f"mean {fmt_number(stats['hot_month_temp'], 1, ' °C')}",
        ),
        (
            "Coldest month",
            stats["cold_month"] or "—",
            f"mean {fmt_number(stats['cold_month_temp'], 1, ' °C')}",
        ),
    ])

    st.markdown(
        f'<div class="mc-note" style="margin-top:0.7rem;">'
        f"<strong>Data quality</strong> — {html.escape(quality_text(df, info))}</div>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="mc-rule"></div>', unsafe_allow_html=True)
    insight_panel(
        "Automatically generated insights",
        generate_insights(df, info),
    )

    st.markdown('<div style="height:0.75rem;"></div>', unsafe_allow_html=True)
    st.caption("About this data: " + provenance_note(info))


# ---------------------------------------------------------------------------
# PAGE 2 — Weather trends
# ---------------------------------------------------------------------------

TREND_OPTIONS = {
    "Daily temperature": ("temperature", "daily"),
    "Monthly average temperature": ("temperature", "monthly_mean"),
    "Daily humidity": ("humidity", "daily"),
    "Monthly average humidity": ("humidity", "monthly_mean"),
    "Daily rainfall": ("rainfall", "daily"),
    "Monthly rainfall totals": ("rainfall", "monthly_sum"),
}


def build_trend_figure(df, variable, mode):
    """Create the Plotly figure for the selected trend chart."""
    meta = VAR_META[variable]
    label = meta["label"]
    unit = meta["unit"]
    color = meta["color"]

    if variable == "rainfall" and mode == "daily":
        subset = df[["date", "rainfall"]].dropna()
        fig = go.Figure(go.Bar(
            x=subset["date"].to_numpy(),
            y=subset["rainfall"],
            name="Daily rainfall",
            marker_color=color,
            marker_line_width=0,
            hovertemplate="%{x|%d %b %Y}<br>%{y:.2f} mm<extra></extra>",
        ))
        y_title = "Daily rainfall (mm)"
        show_legend = False

    elif variable == "rainfall" and mode == "monthly_sum":
        monthly = monthly_series(df, "rainfall", "sum")
        fig = go.Figure(go.Bar(
            x=monthly["month"].to_numpy(),
            y=monthly["value"],
            name="Monthly rainfall",
            marker_color=color,
            marker_line_width=0,
            hovertemplate="%{x|%b %Y}<br>%{y:.1f} mm<extra></extra>",
        ))
        y_title = "Monthly rainfall total (mm)"
        show_legend = False

    elif mode == "monthly_mean":
        monthly = monthly_series(df, variable, "mean")
        fig = go.Figure(go.Scatter(
            x=monthly["month"].to_numpy(),
            y=monthly["value"],
            mode="lines+markers",
            name=f"Monthly {label.lower()}",
            line=dict(color=color, width=2),
            marker=dict(size=7, color=color, line=dict(width=0)),
            hovertemplate=f"%{{x|%b %Y}}<br>%{{y:.1f}} {unit}<extra></extra>",
        ))
        y_title = f"Monthly mean {label.lower()} ({unit})"
        show_legend = False

    else:
        subset = df[["date", variable]].dropna()
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=subset["date"].to_numpy(),
            y=subset[variable],
            mode="lines",
            name=f"Daily {label.lower()}",
            line=dict(color=color, width=1.4),
            hovertemplate=f"%{{x|%d %b %Y}}<br>%{{y:.1f}} {unit}<extra></extra>",
        ))
        rolling = subset[variable].rolling(7, min_periods=4).mean()
        if rolling.notna().sum() >= 2:
            fig.add_trace(go.Scatter(
                x=subset["date"].to_numpy(),
                y=rolling,
                mode="lines",
                name="7-day average",
                line=dict(color="#1F2933", width=2),
                hovertemplate=f"%{{x|%d %b %Y}}<br>7-day average %{{y:.1f}} {unit}<extra></extra>",
            ))
        mean_value = subset[variable].mean()
        if pd.notna(mean_value):
            fig.add_hline(
                y=mean_value,
                line_dash="dot",
                line_color="#B7BEC7",
                line_width=1,
                annotation_text=f"Mean {mean_value:.1f} {unit}",
                annotation_position="top left",
                annotation_font=dict(size=10, color="#7B848F"),
            )
        y_title = f"{label} ({unit})"
        show_legend = True

    return style_figure(fig, height=410, y_title=y_title, show_legend=show_legend)


def trend_cards(df, variable):
    """Summary cards for the filtered weather-trend period."""
    if variable == "temperature":
        subset = df[["date", "temperature"]].dropna()
        if subset.empty:
            return [("Temperature", "—", "No valid readings in this period")]
        return [
            ("Average temperature", fmt_number(subset["temperature"].mean(), 1, " °C"),
             f"{len(subset):,} valid days"),
            ("Highest temperature", fmt_number(subset["temperature"].max(), 1, " °C"),
             f"on {fmt_date(subset.loc[subset['temperature'].idxmax(), 'date'])}"),
            ("Lowest temperature", fmt_number(subset["temperature"].min(), 1, " °C"),
             f"on {fmt_date(subset.loc[subset['temperature'].idxmin(), 'date'])}"),
            ("Coverage", f"{100.0 * len(subset) / len(df):.0f} %",
             f"of {len(df):,} days have a reading"),
        ]

    if variable == "humidity":
        subset = df[["date", "humidity"]].dropna()
        if subset.empty:
            return [("Humidity", "—", "No valid readings in this period")]
        return [
            ("Average humidity", fmt_number(subset["humidity"].mean(), 1, " %"),
             f"{len(subset):,} valid days"),
            ("Highest humidity", fmt_number(subset["humidity"].max(), 1, " %"),
             f"on {fmt_date(subset.loc[subset['humidity'].idxmax(), 'date'])}"),
            ("Lowest humidity", fmt_number(subset["humidity"].min(), 1, " %"),
             f"on {fmt_date(subset.loc[subset['humidity'].idxmin(), 'date'])}"),
            ("Coverage", f"{100.0 * len(subset) / len(df):.0f} %",
             f"of {len(df):,} days have a reading"),
        ]

    subset = df[["date", "rainfall"]].dropna()
    missing = int(df["rainfall"].isna().sum())
    if subset.empty:
        return [("Rainfall", "—", "No valid readings in this period")]
    wettest_index = subset["rainfall"].idxmax()
    return [
        ("Total rainfall", fmt_number(subset["rainfall"].sum(), 1, " mm"),
         f"{missing} missing day(s) excluded"),
        ("Wettest day", fmt_number(subset["rainfall"].max(), 2, " mm"),
         f"on {fmt_date(subset.loc[wettest_index, 'date'])}"),
        ("Rainy days", f"{int((subset['rainfall'] >= 0.1).sum()):,}",
         "days with at least 0.1 mm"),
        ("Valid rainfall days", f"{len(subset):,}",
         f"of {len(df):,} days in the period"),
    ]


def trend_caption(variable, mode):
    """Explain how to read the selected chart."""
    if variable == "rainfall" and mode == "daily":
        return (
            "Each bar is one day's rainfall. A zero is a genuine observation of no "
            "rain; a gap is a missing observation and is never replaced with zero."
        )
    if variable == "rainfall" and mode == "monthly_sum":
        return (
            "Monthly totals add only days with valid rainfall. A month with missing "
            "rainfall days may therefore undercount the true monthly total."
        )
    if mode == "monthly_mean":
        return (
            "Monthly averages use only days with valid observations. Missing days are "
            "excluded, not filled with estimates."
        )
    return (
        "Daily values are NASA POWER day-level estimates where applicable. Gaps show "
        "missing observations, and the darker line is a seven-day moving average."
    )


def page_trends():
    page_header(
        "Microclimate / Trends",
        "Weather trends",
        "Explore daily and monthly temperature, humidity and rainfall patterns "
        "within any date window in the active dataset.",
    )
    df, info = active_data()
    if df.empty:
        render_empty_state()
        return

    minimum = df["date"].min().date()
    maximum = df["date"].max().date()

    controls = st.columns([1.05, 1.45], gap="large")
    with controls[0]:
        chart_name = st.selectbox(
            "Chart", list(TREND_OPTIONS),
            key=f"trend_chart_{dataset_version()}",
        )
    with controls[1]:
        if minimum == maximum:
            st.caption(f"Only one date is available: {fmt_date(minimum)}.")
            start = end = minimum
        else:
            picked = st.date_input(
                "Date range",
                value=(minimum, maximum),
                min_value=minimum,
                max_value=maximum,
                key=f"trend_range_{dataset_version()}",
            )
            start, end = unpack_date_range(picked)

    if start is None or end is None:
        st.info("Select both a start and end date.")
        return
    if start > end:
        st.error("The start date must be on or before the end date.")
        return

    filtered = df[
        (df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))
    ]
    if filtered.empty:
        st.warning("No observations fall inside the selected date range.")
        return

    variable, mode = TREND_OPTIONS[chart_name]
    fig = build_trend_figure(filtered, variable, mode)

    with st.container(border=True):
        chart_heading(
            chart_name,
            f"{info.get('location', 'Dataset')} · {fmt_date(start)} – {fmt_date(end)} "
            f"· {len(filtered):,} daily records",
        )
        st.plotly_chart(fig, use_container_width=True, theme=None, config=PLOT_CONFIG)

    render_stat_cards(trend_cards(filtered, variable))
    st.caption(trend_caption(variable, mode))
    st.caption("About this data: " + provenance_note(info))


# ---------------------------------------------------------------------------
# PAGE 3 — Seasonal analysis
# ---------------------------------------------------------------------------

def season_table(df):
    """Build one summary row per UAE meteorological season."""
    rows = []
    for index, season in enumerate(SEASONS):
        subset = df[df["date"].dt.month.isin(season["months"])]
        temperature = subset["temperature"].dropna()
        humidity = subset["humidity"].dropna()
        rainfall = subset["rainfall"].dropna()
        rows.append({
            "Season": season["name"],
            "Months": season["label"],
            "Avg temperature (°C)": float(temperature.mean()) if len(temperature) else np.nan,
            "Avg humidity (%)": float(humidity.mean()) if len(humidity) else np.nan,
            "Total rainfall (mm)": float(rainfall.sum()) if len(rainfall) else np.nan,
            "Rainy days": int((rainfall >= 0.1).sum()),
            "Days with data": int(len(temperature)),
            "order": index,
        })
    return pd.DataFrame(rows)


def season_bar_figure(table, column, color, y_title, decimals=1):
    """Simple bar chart with value labels for a seasonal statistic."""
    fig = go.Figure(go.Bar(
        x=table["Season"],
        y=table[column],
        marker_color=color,
        marker_line_width=0,
        text=[fmt_number(value, decimals) for value in table[column]],
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{x}<br>%{y:.1f}<extra></extra>",
        name=column,
    ))
    return style_figure(fig, height=330, y_title=y_title)


def season_extreme_cards(table):
    """Cards identifying the warmest, coolest, wettest and most humid seasons."""
    temperature = table.dropna(subset=["Avg temperature (°C)"])
    humidity = table.dropna(subset=["Avg humidity (%)"])
    rainfall = table.dropna(subset=["Total rainfall (mm)"])

    if len(temperature):
        warm = temperature.loc[temperature["Avg temperature (°C)"].idxmax()]
        cool = temperature.loc[temperature["Avg temperature (°C)"].idxmin()]
        warm_card = (
            "Warmest season", warm["Season"],
            f"{fmt_number(warm['Avg temperature (°C)'], 1, ' °C')} average",
        )
        cool_card = (
            "Coolest season", cool["Season"],
            f"{fmt_number(cool['Avg temperature (°C)'], 1, ' °C')} average",
        )
    else:
        warm_card = ("Warmest season", "—", "No valid temperature readings")
        cool_card = ("Coolest season", "—", "No valid temperature readings")

    if len(rainfall):
        wet = rainfall.loc[rainfall["Total rainfall (mm)"].idxmax()]
        wet_card = (
            "Wettest season", wet["Season"],
            f"{fmt_number(wet['Total rainfall (mm)'], 1, ' mm')} recorded",
        )
    else:
        wet_card = ("Wettest season", "—", "No valid rainfall readings")

    if len(humidity):
        humid = humidity.loc[humidity["Avg humidity (%)"].idxmax()]
        humid_card = (
            "Most humid season", humid["Season"],
            f"{fmt_number(humid['Avg humidity (%)'], 1, ' %')} average",
        )
    else:
        humid_card = ("Most humid season", "—", "No valid humidity readings")

    return [warm_card, cool_card, wet_card, humid_card]


def page_seasonal():
    page_header(
        "Microclimate / Seasons",
        "Seasonal analysis",
        "Compare temperature, humidity and rainfall across the UAE's four "
        "meteorological seasons.",
    )
    df, info = active_data()
    if df.empty:
        render_empty_state()
        return

    with st.expander("How seasons are defined", expanded=False):
        st.markdown(
            "MicroClimate uses **meteorological seasons**, which group whole calendar "
            "months. Statistics for a season pool every year present in the dataset."
        )
        for season in SEASONS:
            st.markdown(
                f"- **{season['name']} ({season['label']}):** {season['description']}"
            )
        st.caption(
            "Season labels are based on month number, not on a single continuous "
            "period. December of one year is grouped with January and February of the "
            "next year. Pooling across years describes the typical seasonal climate "
            "in this dataset."
        )

    context_strip(dataset_context_items(info))
    table = season_table(df)
    render_stat_cards(season_extreme_cards(table), accent_first=False)

    st.markdown('<div style="height:0.7rem;"></div>', unsafe_allow_html=True)

    chart_columns = st.columns(2, gap="large")
    with chart_columns[0]:
        with st.container(border=True):
            chart_heading(
                "Average temperature by season",
                "Daily mean temperature, pooled across all years in the dataset",
            )
            st.plotly_chart(
                season_bar_figure(
                    table, "Avg temperature (°C)",
                    VAR_META["temperature"]["color"],
                    "Average temperature (°C)",
                ),
                use_container_width=True, theme=None, config=PLOT_CONFIG,
            )
    with chart_columns[1]:
        with st.container(border=True):
            chart_heading(
                "Average humidity by season",
                "Daily relative humidity, pooled across all years",
            )
            st.plotly_chart(
                season_bar_figure(
                    table, "Avg humidity (%)",
                    VAR_META["humidity"]["color"],
                    "Average relative humidity (%)",
                ),
                use_container_width=True, theme=None, config=PLOT_CONFIG,
            )

    with st.container(border=True):
        chart_heading(
            "Total rainfall by season",
            "Season totals use only days with valid rainfall observations",
        )
        st.plotly_chart(
            season_bar_figure(
                table, "Total rainfall (mm)",
                VAR_META["rainfall"]["color"],
                "Total rainfall (mm)",
            ),
            use_container_width=True, theme=None, config=PLOT_CONFIG,
        )

    st.markdown('<div style="height:0.4rem;"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        chart_heading("Seasonal statistics", "Pooled values for the active dataset")
        display = table.drop(columns=["order"])
        st.dataframe(
            display,
            hide_index=True,
            width="stretch",
            column_config={
                "Season": st.column_config.TextColumn("Season"),
                "Months": st.column_config.TextColumn("Months"),
                "Avg temperature (°C)": st.column_config.NumberColumn(format="%.1f"),
                "Avg humidity (%)": st.column_config.NumberColumn(format="%.1f"),
                "Total rainfall (mm)": st.column_config.NumberColumn(format="%.1f"),
                "Rainy days": st.column_config.NumberColumn(format="%d"),
                "Days with data": st.column_config.NumberColumn(format="%d"),
            },
        )

    st.caption(
        "Rainy days count days with at least 0.1 mm. Season totals aggregate every "
        "year in the dataset; missing rainfall days are excluded, never treated as zero."
    )
    st.caption("About this data: " + provenance_note(info))


# ---------------------------------------------------------------------------
# PAGE 4 — Location comparison
# ---------------------------------------------------------------------------

def data_source_descriptor(name, start_date, end_date, online, allow_fallback):
    """
    Resolve data for one comparison location.

    Order: NASA POWER (if online), then newest saved dataset covering the range,
    then the bundled illustrative sample. Returns (frame, descriptor, note).
    """
    location = LOCATIONS[name]
    note = None

    if online:
        try:
            frame = fetch_nasa_power(
                location["lat"], location["lon"], start_date, end_date
            )
            descriptor = {
                "label": "NASA POWER API",
                "badge": "api",
                "illustrative": False,
                "detail": f"retrieved {datetime.now().strftime('%d %b %Y %H:%M')}",
            }
            return frame.copy(), descriptor, None
        except DataRetrievalError as exc:
            note = f"{name}: {exc}"
    else:
        note = f"{name}: NASA POWER is unreachable in offline mode."

    if allow_fallback:
        saved, saved_info = find_saved_dataset_for(name, start_date, end_date)
        if saved is not None:
            descriptor = {
                "label": (
                    "Saved dataset ("
                    f"{fmt_date(saved_info.get('start'))} – "
                    f"{fmt_date(saved_info.get('end'))})"
                ),
                "badge": "upload",
                "illustrative": bool(saved_info.get("illustrative")),
                "detail": "local saved copy",
            }
            return saved, descriptor, note

        sample = sample_for_location(name, start_date, end_date)
        if sample is not None and len(sample) >= 7:
            descriptor = {
                "label": "Illustrative sample",
                "badge": "sample",
                "illustrative": True,
                "detail": "synthetic data, not real observations",
            }
            return sample, descriptor, note

    return None, None, note


def build_comparison(selected_names, start_date, end_date, allow_fallback, online=None):
    """
    Build the complete multi-location comparison.

    This function performs no Streamlit calls, which keeps it testable.
    Returns (result_dictionary_or_None, list_of_messages).
    """
    messages = []
    if online is None:
        online = check_internet()

    frames = {}
    descriptors = {}
    for name in selected_names:
        frame, descriptor, note = data_source_descriptor(
            name, start_date, end_date, online, allow_fallback
        )
        if note:
            messages.append(note)
        if frame is None or frame.empty:
            messages.append(f"{name}: no usable data was found for the requested range.")
            continue

        clean, _ = apply_physical_checks(prepare_dataframe(frame))
        clean = clean[
            (clean["date"] >= pd.Timestamp(start_date))
            & (clean["date"] <= pd.Timestamp(end_date))
        ].reset_index(drop=True)
        if len(clean) < 7:
            messages.append(
                f"{name}: fewer than seven daily observations were available."
            )
            continue
        frames[name] = clean
        descriptors[name] = descriptor

    if len(frames) < 2:
        messages.append("At least two locations with usable data are required.")
        return None, messages

    series = {
        name: frame.set_index("date")[NUMERIC_COLUMNS]
        for name, frame in frames.items()
    }
    joined = pd.concat(series, axis=1, join="inner").sort_index()
    if len(joined) < 7:
        messages.append(
            "The selected locations share fewer than seven dates. Try a wider date range."
        )
        return None, messages

    stats_rows = []
    for name in frames:
        temperature = joined[(name, "temperature")].dropna()
        humidity = joined[(name, "humidity")].dropna()
        rainfall = joined[(name, "rainfall")].dropna()
        coverage = int(joined[name].notna().any(axis=1).sum())
        stats_rows.append({
            "location": name,
            "avg_temp": float(temperature.mean()) if len(temperature) else np.nan,
            "avg_humidity": float(humidity.mean()) if len(humidity) else np.nan,
            "total_rainfall": float(rainfall.sum()) if len(rainfall) else np.nan,
            "missing_rain_days": int(joined[(name, "rainfall")].isna().sum()),
            "valid_days": coverage,
            "source": descriptors[name]["label"],
        })

    long_parts = []
    for name in frames:
        part = joined[name].reset_index()
        part["location"] = name
        long_parts.append(part)
    long_df = pd.concat(long_parts, ignore_index=True)

    result = {
        "frames": frames,
        "descriptors": descriptors,
        "joined": joined,
        "long": long_df,
        "stats": pd.DataFrame(stats_rows),
        "common_dates": int(len(joined)),
        "range_start": joined.index.min(),
        "range_end": joined.index.max(),
        "requested_start": start_date,
        "requested_end": end_date,
        "generated_at": datetime.now(),
        "online": online,
        "messages": messages,
    }
    return result, messages


def comparison_cards(result):
    """Headline cards for a completed comparison."""
    stats_df = result["stats"]
    descriptors = result["descriptors"]

    temperature = stats_df.dropna(subset=["avg_temp"])
    rainfall = stats_df.dropna(subset=["total_rainfall"])

    if len(temperature):
        warm = temperature.loc[temperature["avg_temp"].idxmax()]
        warm_card = (
            "Warmest location", warm["location"],
            f"{fmt_number(warm['avg_temp'], 1, ' °C')} average",
        )
    else:
        warm_card = ("Warmest location", "—", "No valid temperature data")

    if len(rainfall):
        wet = rainfall.loc[rainfall["total_rainfall"].idxmax()]
        wet_card = (
            "Wettest location", wet["location"],
            f"{fmt_number(wet['total_rainfall'], 1, ' mm')} recorded",
        )
    else:
        wet_card = ("Wettest location", "—", "No valid rainfall data")

    api_count = sum(1 for item in descriptors.values() if item["badge"] == "api")
    offline_count = len(descriptors) - api_count
    source_value = f"{api_count} / {len(descriptors)}"
    source_note = "locations from NASA POWER"
    if offline_count:
        source_note = f"{offline_count} use saved or sample data"

    return [
        (
            "Common comparison dates",
            f"{result['common_dates']:,}",
            f"{fmt_date(result['range_start'])} – {fmt_date(result['range_end'])}",
        ),
        warm_card,
        wet_card,
        ("Data sources", source_value, source_note),
    ]


def comparison_insights(stats_df, common_dates):
    """Generate plain-language differences between the compared locations."""
    insights = []
    temperature = stats_df.dropna(subset=["avg_temp"])
    humidity = stats_df.dropna(subset=["avg_humidity"])
    rainfall = stats_df.dropna(subset=["total_rainfall"])

    if len(temperature) >= 2:
        warm = temperature.loc[temperature["avg_temp"].idxmax()]
        cool = temperature.loc[temperature["avg_temp"].idxmin()]
        insights.append(
            f"{warm['location']} was the warmest location at "
            f"{fmt_number(warm['avg_temp'], 1, ' °C')}, while {cool['location']} was "
            f"coolest at {fmt_number(cool['avg_temp'], 1, ' °C')} — a difference of "
            f"{fmt_number(warm['avg_temp'] - cool['avg_temp'], 1, ' °C')}."
        )

    if len(humidity) >= 2:
        humid = humidity.loc[humidity["avg_humidity"].idxmax()]
        dry = humidity.loc[humidity["avg_humidity"].idxmin()]
        insights.append(
            f"{humid['location']} averaged the highest relative humidity "
            f"({fmt_number(humid['avg_humidity'], 1, ' %')}); {dry['location']} was "
            f"driest on average ({fmt_number(dry['avg_humidity'], 1, ' %')})."
        )

    if len(rainfall) >= 2:
        wet = rainfall.loc[rainfall["total_rainfall"].idxmax()]
        dry = rainfall.loc[rainfall["total_rainfall"].idxmin()]
        insights.append(
            f"{wet['location']} recorded the most rainfall "
            f"({fmt_number(wet['total_rainfall'], 1, ' mm')}), compared with "
            f"{fmt_number(dry['total_rainfall'], 1, ' mm')} at {dry['location']}."
        )

    insights.append(
        f"All locations were compared using the same {common_dates:,} dates, so the "
        "differences reflect location rather than different time windows. Rainfall "
        "totals exclude missing days, so check the missing-day column before ranking "
        "dry locations."
    )
    return insights


def comparison_temperature_figure(long_df, names):
    """Monthly mean temperature lines for every compared location."""
    fig = go.Figure()
    subset = long_df.dropna(subset=["temperature"]).assign(
        month=lambda frame: frame["date"].dt.to_period("M").dt.to_timestamp()
    )
    for index, name in enumerate(names):
        grouped = subset[subset["location"] == name].groupby("month")["temperature"].mean()
        fig.add_trace(go.Scatter(
            x=grouped.index,
            y=grouped.to_numpy(),
            mode="lines+markers",
            name=name,
            line=dict(color=LOCATION_COLORS[index % len(LOCATION_COLORS)], width=2),
            marker=dict(size=6),
            hovertemplate=(
                "%{x|%b %Y}<br>" + name + ": %{y:.1f} °C<extra></extra>"
            ),
        ))
    return style_figure(
        fig, height=400, y_title="Monthly mean temperature (°C)", show_legend=True,
    )


def comparison_rainfall_figure(long_df, names):
    """Monthly rainfall totals as grouped bars for every compared location."""
    fig = go.Figure()
    subset = long_df.dropna(subset=["rainfall"]).assign(
        month=lambda frame: frame["date"].dt.to_period("M").dt.to_timestamp()
    )
    for index, name in enumerate(names):
        grouped = subset[subset["location"] == name].groupby("month")["rainfall"].sum(min_count=1)
        fig.add_trace(go.Bar(
            x=grouped.index,
            y=grouped.to_numpy(),
            name=name,
            marker_color=LOCATION_COLORS[index % len(LOCATION_COLORS)],
            marker_line_width=0,
            hovertemplate=(
                "%{x|%b %Y}<br>" + name + ": %{y:.1f} mm<extra></extra>"
            ),
        ))
    fig.update_layout(barmode="group", bargap=0.2, bargroupgap=0.08)
    return style_figure(
        fig, height=400, y_title="Monthly rainfall total (mm)", show_legend=True,
    )


def render_comparison_result(result):
    """Display a saved comparison result."""
    names = list(result["descriptors"].keys())
    stats_df = result["stats"]

    context_strip([
        (
            "Locations",
            html.escape(", ".join(names)),
        ),
        (
            "Requested period",
            f"{fmt_date(result['requested_start'])} – {fmt_date(result['requested_end'])}",
        ),
        (
            "Common dates",
            f"{result['common_dates']:,} · {fmt_date(result['range_start'])} – "
            f"{fmt_date(result['range_end'])}",
        ),
        (
            "Generated",
            result["generated_at"].strftime("%d %b %Y, %H:%M"),
        ),
    ])

    fallback_names = [
        name for name, descriptor in result["descriptors"].items()
        if descriptor["badge"] != "api"
    ]
    if fallback_names:
        st.warning(
            "These locations use saved or illustrative data rather than a fresh API "
            "response: " + ", ".join(fallback_names) + ". Check the Source column "
            "before drawing conclusions."
        )
    if result.get("messages"):
        with st.expander("Data retrieval notes", expanded=False):
            for message in result["messages"]:
                st.write("- " + message)

    render_stat_cards(comparison_cards(result))
    st.markdown('<div style="height:0.75rem;"></div>', unsafe_allow_html=True)
    insight_panel(
        "What the comparison shows",
        comparison_insights(stats_df, result["common_dates"]),
    )

    st.markdown('<div style="height:0.5rem;"></div>', unsafe_allow_html=True)
    chart_columns = st.columns(2, gap="large")
    with chart_columns[0]:
        with st.container(border=True):
            chart_heading(
                "Monthly temperature pattern",
                "Average daily temperature by location",
            )
            st.plotly_chart(
                comparison_temperature_figure(result["long"], names),
                use_container_width=True, theme=None, config=PLOT_CONFIG,
            )
    with chart_columns[1]:
        with st.container(border=True):
            chart_heading(
                "Monthly rainfall pattern",
                "Grouped monthly totals on the shared comparison dates",
            )
            st.plotly_chart(
                comparison_rainfall_figure(result["long"], names),
                use_container_width=True, theme=None, config=PLOT_CONFIG,
            )

    st.markdown('<div style="height:0.4rem;"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        chart_heading(
            "Statistical summary",
            "Calculated only on the dates shared by every selected location",
        )
        display = stats_df.rename(columns={
            "location": "Location",
            "avg_temp": "Avg temperature (°C)",
            "avg_humidity": "Avg humidity (%)",
            "total_rainfall": "Total rainfall (mm)",
            "missing_rain_days": "Missing rainfall days",
            "valid_days": "Valid days",
            "source": "Source",
        })
        st.dataframe(
            display,
            hide_index=True,
            width="stretch",
            column_config={
                "Avg temperature (°C)": st.column_config.NumberColumn(format="%.1f"),
                "Avg humidity (%)": st.column_config.NumberColumn(format="%.1f"),
                "Total rainfall (mm)": st.column_config.NumberColumn(format="%.1f"),
                "Missing rainfall days": st.column_config.NumberColumn(format="%d"),
                "Valid days": st.column_config.NumberColumn(format="%d"),
            },
        )
    st.caption(
        "Monthly values use only valid observations within the shared dates. "
        "Rainfall is a daily total; monthly bars add those daily totals by month."
    )


def page_comparison():
    page_header(
        "Microclimate / Compare",
        "Location comparison",
        "Compare two or more UAE locations over the same dates, using consistent "
        "units and a shared set of observations.",
    )

    active_df, active_info = active_data()
    today = date.today()
    default_start = today - timedelta(days=730)
    default_end = today - timedelta(days=2)
    try:
        active_start = pd.Timestamp(active_info.get("start")).date()
        active_end = pd.Timestamp(active_info.get("end")).date()
        if (active_end - active_start).days >= 60 and active_end <= today:
            default_start, default_end = active_start, active_end
    except (TypeError, ValueError):
        pass

    with st.form("comparison_form"):
        selected = st.multiselect(
            "Locations",
            options=list(LOCATIONS),
            default=["Dubai", "Abu Dhabi"],
            max_selections=7,
            help="Choose at least two UAE locations.",
        )
        date_columns = st.columns(2)
        start_date = date_columns[0].date_input(
            "Start date",
            value=default_start,
            min_value=date(1981, 1, 1),
            max_value=today,
            key="comparison_start",
        )
        end_date = date_columns[1].date_input(
            "End date",
            value=default_end,
            min_value=date(1981, 1, 1),
            max_value=today,
            key="comparison_end",
        )
        allow_fallback = st.checkbox(
            "Use saved or illustrative sample data when the API is unavailable",
            value=True,
            help=(
                "Saved datasets are checked first. The bundled illustrative sample is "
                "used only as a clearly labelled final fallback."
            ),
        )
        submitted = st.form_submit_button(
            "Compare locations", type="primary", use_container_width=False
        )

    if submitted:
        if len(selected) < 2:
            st.error("Select at least two locations to compare.")
        elif start_date > end_date:
            st.error("The start date must be on or before the end date.")
        elif (end_date - start_date).days < 6:
            st.error("Choose a date range covering at least seven days.")
        else:
            online = check_internet()
            with st.status("Building comparison", expanded=True) as status:
                st.write(
                    f"Requested {len(selected)} locations from "
                    f"{fmt_date(start_date)} to {fmt_date(end_date)}."
                )
                if not online:
                    if allow_fallback:
                        st.write(
                            "No internet connection detected. Using local saved or "
                            "illustrative data where available."
                        )
                    else:
                        st.write("No internet connection detected.")
                result, messages = build_comparison(
                    selected, start_date, end_date, allow_fallback, online=online
                )
                if result is None:
                    status.update(label="Comparison could not be built", state="error")
                    for message in messages:
                        st.error(message)
                else:
                    st.session_state["comparison_result"] = result
                    status.update(
                        label=f"Comparison ready — {result['common_dates']:,} shared dates",
                        state="complete",
                    )

    result = st.session_state.get("comparison_result")
    if result is None:
        st.markdown(
            '<div class="mc-empty">Choose two or more locations and a date range, '
            "then select <strong>Compare locations</strong>. The first comparison may "
            "take a few seconds while NASA POWER responds.</div>",
            unsafe_allow_html=True,
        )
        st.caption(
            "Comparisons always intersect the dates available for every location. "
            "Saved datasets are preferred over the illustrative sample when offline."
        )
        return

    render_comparison_result(result)


# ---------------------------------------------------------------------------
# PAGE 5 — Anomaly detection
# ---------------------------------------------------------------------------

ANOMALY_VARIABLES = {
    "Temperature": "temperature",
    "Humidity": "humidity",
    "Rainfall": "rainfall",
}


def classify_observation(variable, value):
    """Separate physically impossible values from plausible extremes."""
    meta = VAR_META[variable]
    if value < meta["min"] or value > meta["max"]:
        return "Possible measurement error"
    return "Unusual, but physically plausible"


def detect_anomalies(
    df, variable, methods, z_threshold=2.5, iqr_factor=1.5, baseline="monthly"
):
    """
    Flag unusual observations using the Z-score and/or IQR methods.

    `baseline="monthly"` compares each observation with the mean for the same
    calendar month, removing the normal seasonal cycle. `baseline="full"` compares
    with the whole-dataset mean.

    Returns (anomalies_dataframe, details_dictionary, error_message).
    """
    subset = df[["date", variable]].dropna().reset_index(drop=True)
    count = len(subset)
    if count < 8:
        return None, None, (
            f"At least 8 valid {VAR_META[variable]['label'].lower()} readings are "
            f"needed; this dataset has {count}."
        )

    values = subset[variable].astype(float)
    subset["calendar_month"] = subset["date"].dt.month
    if baseline == "monthly":
        baseline_means = subset.groupby("calendar_month")[variable].transform("mean")
    else:
        baseline_means = pd.Series(values.mean(), index=subset.index)
    subset["baseline_mean"] = baseline_means
    departures = values - subset["baseline_mean"]
    subset["departure"] = departures

    departure_mean = float(departures.mean())
    standard_deviation = float(departures.std(ddof=1))
    if pd.isna(standard_deviation) or standard_deviation == 0:
        return None, None, (
            "All departures from the chosen baseline are identical, so anomaly "
            "statistics cannot be calculated."
        )

    use_z = "Z-score" in methods
    use_iqr = "IQR" in methods
    if not use_z and not use_iqr:
        return None, None, "Select at least one detection method."

    q1 = float(departures.quantile(0.25))
    q3 = float(departures.quantile(0.75))
    iqr = q3 - q1
    lower_fence = q1 - iqr_factor * iqr
    upper_fence = q3 + iqr_factor * iqr

    if use_iqr and iqr == 0:
        if not use_z:
            return None, None, (
                "The interquartile range is zero, so IQR fences cannot be calculated. "
                "Use the Z-score method instead."
            )
        use_iqr = False

    z_scores = (departures - departure_mean) / standard_deviation
    z_mask = z_scores.abs() >= z_threshold if use_z else pd.Series(
        False, index=values.index
    )
    iqr_mask = (
        (departures < lower_fence) | (departures > upper_fence)
        if use_iqr else pd.Series(False, index=values.index)
    )
    combined_mask = z_mask | iqr_mask

    flagged = subset.loc[combined_mask].copy()
    reasons = []
    method_labels = []
    for index in flagged.index:
        month_name = subset.at[index, "date"].strftime("%B")
        baseline_label = (
            f"{month_name} baseline"
            if baseline == "monthly"
            else "whole-dataset baseline"
        )
        parts = []
        labels = []
        if bool(z_mask.loc[index]):
            parts.append(
                f"Z-score {z_scores.loc[index]:+.2f} against the {baseline_label} "
                f"(threshold ±{z_threshold:.2f})"
            )
            labels.append("Z-score")
        if bool(iqr_mask.loc[index]):
            parts.append(
                f"departure outside the IQR fence {lower_fence:.1f} to "
                f"{upper_fence:.1f} (against the {baseline_label})"
            )
            labels.append("IQR")
        reasons.append("; ".join(parts))
        method_labels.append(" + ".join(labels))
    flagged["z"] = z_scores.loc[combined_mask].to_numpy()
    flagged["Method"] = method_labels
    flagged["Reason"] = reasons
    flagged["Classification"] = flagged[variable].apply(
        lambda value: classify_observation(variable, value)
    )
    flagged = flagged.sort_values("date").reset_index(drop=True)

    details = {
        "n": count,
        "raw_mean": float(values.mean()),
        "baseline": baseline,
        "departure_mean": departure_mean,
        "sd": standard_deviation,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower": lower_fence,
        "upper": upper_fence,
        "z_threshold": z_threshold,
        "iqr_factor": iqr_factor,
        "use_z": use_z,
        "use_iqr": use_iqr,
    }
    return flagged, details, None


def anomaly_figure(df, variable, anomalies, details):
    """Time series with flagged observations highlighted."""
    subset = df[["date", variable]].dropna()
    meta = VAR_META[variable]
    fig = go.Figure()

    if variable == "rainfall":
        fig.add_trace(go.Bar(
            x=subset["date"].to_numpy(), y=subset[variable],
            name="Daily rainfall", marker_color="#B8C2CE", marker_line_width=0,
            hovertemplate="%{x|%d %b %Y}<br>%{y:.2f} mm<extra></extra>",
        ))
    else:
        fig.add_trace(go.Scatter(
            x=subset["date"].to_numpy(), y=subset[variable],
            mode="lines", name=f"Daily {meta['label'].lower()}",
            line=dict(color="#98A4B2", width=1.3),
            hovertemplate=f"%{{x|%d %b %Y}}<br>%{{y:.1f}} {meta['unit']}<extra></extra>",
        ))

    if len(anomalies):
        fig.add_trace(go.Scatter(
            x=anomalies["date"].to_numpy(), y=anomalies[variable],
            mode="markers", name="Flagged observation",
            marker=dict(
                symbol="x", size=10, color=VAR_META["temperature"]["color"],
                line=dict(width=2, color=VAR_META["temperature"]["color"]),
            ),
            hovertemplate=(
                "%{x|%d %b %Y}<br>Flagged value %{y:.1f} "
                + meta["unit"] + "<extra></extra>"
            ),
        ))

    if details["baseline"] == "full":
        if details["use_z"]:
            upper = details["raw_mean"] + details["z_threshold"] * details["sd"]
            lower = details["raw_mean"] - details["z_threshold"] * details["sd"]
            for bound in (upper, lower):
                fig.add_hline(
                    y=bound, line_dash="dot", line_color="#E4A7B1", line_width=1,
                )
            fig.add_hline(
                y=details["raw_mean"], line_dash="dash", line_color="#B7BEC7",
                line_width=1, annotation_text="Mean",
                annotation_position="top left",
                annotation_font=dict(size=10, color="#8A929C"),
            )
        if details["use_iqr"]:
            for bound in (details["lower"], details["upper"]):
                fig.add_hline(
                    y=details["raw_mean"] + bound,
                    line_dash="dashdot", line_color="#C7CDD4", line_width=1,
                )

    return style_figure(
        fig, height=380, y_title=f"{meta['label']} ({meta['unit']})",
        show_legend=True,
    )


def page_anomalies():
    page_header(
        "Microclimate / Anomalies",
        "Anomaly detection",
        "Identify statistically unusual weather observations and distinguish them "
        "from values that are physically impossible.",
    )
    df, info = active_data()
    if df.empty:
        render_empty_state()
        return

    st.markdown(
        '<div class="mc-callout"><strong>Unusual is not the same as wrong.</strong> '
        "A value can be statistically rare yet completely real — a heatwave or a "
        "heavy storm is an extreme, not an error. MicroClimate therefore reports "
        "statistical outliers separately from confirmed data errors (values outside "
        "physically possible ranges), which are excluded before analysis.</div>",
        unsafe_allow_html=True,
    )

    with st.expander("How detection works", expanded=False):
        st.markdown(
            "- **Z-score:** measures how many standard deviations a value lies from "
            "the mean. The default threshold is ±2.5 standard deviations.\n"
            "- **Interquartile range (IQR):** flags values beyond "
            "Q1 − k × IQR or Q3 + k × IQR, where Q1 and Q3 are the 25th and 75th "
            "percentiles. The default multiplier is 1.5; 3.0 flags only far outliers.\n"
            "- **Baseline:** the default calendar-month baseline compares each day "
            "with the average for the same calendar month across the dataset. This "
            "removes the normal seasonal cycle, so a hot day in July is not treated "
            "the same way as an equally hot day in January. The whole-dataset "
            "baseline compares every value with one overall mean.\n"
            "- **Physical checks:** humidity must be 0–100 %, rainfall cannot be "
            "negative, and temperature must lie between −60 °C and 60 °C. Values "
            "outside these ranges are treated as confirmed data errors."
        )
        st.caption(
            "Thresholds are adjustable. Smaller thresholds flag more observations. "
            "Both methods are statistical rules, not proof that a reading is wrong."
        )

    context_strip(dataset_context_items(info))

    controls = st.columns([1.0, 1.5, 1.4], gap="large")
    with controls[0]:
        variable_label = st.selectbox(
            "Variable", list(ANOMALY_VARIABLES),
            key=f"anomaly_variable_{dataset_version()}",
        )
    with controls[1]:
        baseline_label = st.selectbox(
            "Baseline",
            ["Calendar month (seasonal)", "Whole dataset (simple)"],
            index=0,
            key=f"anomaly_baseline_{dataset_version()}",
            help=(
                "The calendar-month baseline compares each reading with the same "
                "month's average, which suits a strongly seasonal climate."
            ),
        )
    with controls[2]:
        methods = st.multiselect(
            "Methods", ["Z-score", "IQR"], default=["Z-score"],
            key=f"anomaly_methods_{dataset_version()}",
            help=(
                "Use one method or both. Results are combined. Z-score is the "
                "default because IQR fences are unstable when many rainfall "
                "readings are exactly zero."
            ),
        )

    second_row = st.columns([1.2, 1.2, 2.2], gap="large")
    with second_row[0]:
        z_threshold = st.slider(
            "Z-score threshold", min_value=1.5, max_value=4.0,
            value=2.5, step=0.25,
            key=f"anomaly_z_{dataset_version()}",
        )
    with second_row[1]:
        iqr_factor = st.selectbox(
            "IQR multiplier", [1.5, 3.0], index=0,
            key=f"anomaly_iqr_{dataset_version()}",
            help="1.5 is the standard fence; 3.0 flags only extreme outliers.",
        )
    with second_row[2]:
        st.caption(
            "The calendar-month baseline is recommended for the UAE's strong "
            "seasonal cycle. Rainfall is intermittent, so its distribution is "
            "often highly skewed; interpret rainfall flags as unusual wet or dry "
            "days rather than errors."
        )

    baseline = "monthly" if baseline_label.startswith("Calendar") else "full"
    baseline_short = "calendar-month" if baseline == "monthly" else "whole-dataset"
    variable = ANOMALY_VARIABLES[variable_label]
    anomalies, details, error = detect_anomalies(
        df, variable, methods, z_threshold=z_threshold, iqr_factor=iqr_factor,
        baseline=baseline,
    )
    if error:
        st.warning(error)
        return

    flagged_count = len(anomalies)
    share = 100.0 * flagged_count / details["n"] if details["n"] else 0.0
    strongest_z = anomalies["z"].abs().max() if flagged_count else np.nan
    errors = info.get("invalid_records") or []

    render_stat_cards([
        (
            "Unusual observations", f"{flagged_count:,}",
            f"of {details['n']:,} valid {VAR_META[variable]['label'].lower()} readings "
            f"· {baseline_short} baseline",
        ),
        ("Share of readings", f"{share:.1f} %", "above the selected thresholds"),
        (
            "Strongest |z|", fmt_number(strongest_z, 2),
            f"standard deviations from the {baseline_short} mean"
            if flagged_count else "no flagged values",
        ),
        (
            "Confirmed data errors", f"{len(errors):,}",
            "excluded at load time" if errors else "none detected",
        ),
    ])

    st.markdown('<div style="height:0.7rem;"></div>', unsafe_allow_html=True)

    with st.container(border=True):
        chart_heading(
            f"{variable_label} with flagged observations",
            f"{details['n']:,} valid readings · {baseline_short} baseline · "
            f"Z-score threshold ±{z_threshold:.2f} · "
            f"IQR multiplier {iqr_factor:g}",
        )
        st.plotly_chart(
            anomaly_figure(df, variable, anomalies, details),
            use_container_width=True, theme=None, config=PLOT_CONFIG,
        )
        if baseline == "monthly":
            st.caption(
                "Flagged points are judged against their own calendar-month average. "
                "Fixed fences are therefore not drawn: a value can be unusual for its "
                "month even while sitting inside the overall dataset range. "
                "Red crosses mark flagged observations; they are not automatically errors."
            )
        else:
            st.caption(
                "Grey lines show the overall mean and the selected statistical fences. "
                "Red crosses mark flagged observations; they are not automatically errors."
            )

    with st.container(border=True):
        chart_heading(
            "Flagged observations",
            "Newest first. A single value may be flagged by one or both methods.",
        )
        if flagged_count == 0:
            st.success("No observations crossed the selected thresholds.")
        else:
            table = pd.DataFrame({
                "Date": anomalies["date"],
                "Variable": variable_label,
                "Value": anomalies[variable],
                "Baseline mean": anomalies["baseline_mean"],
                "Departure": anomalies["departure"],
                "Z-score": anomalies["z"],
                "Method": anomalies["Method"],
                "Reason": anomalies["Reason"],
                "Classification": anomalies["Classification"],
            }).sort_values("Date", ascending=False)
            st.dataframe(
                table,
                hide_index=True,
                width="stretch",
                column_config={
                    "Date": st.column_config.DateColumn(format="YYYY-MM-DD"),
                    "Value": st.column_config.NumberColumn(
                        f"{VAR_META[variable]['label']} ({VAR_META[variable]['unit']})",
                        format="%.2f",
                    ),
                    "Baseline mean": st.column_config.NumberColumn(
                        "Baseline mean", format="%.2f",
                    ),
                    "Departure": st.column_config.NumberColumn(
                        f"Departure ({VAR_META[variable]['unit']})", format="%+.2f",
                    ),
                    "Z-score": st.column_config.NumberColumn(format="%+.2f"),
                },
            )
            st.caption(
                f"Departure = recorded value − {baseline_short} baseline mean. "
                "Confirmed data errors are excluded from this table because they are "
                "set to missing before analysis."
            )
            st.download_button(
                "Download flagged observations (CSV)",
                data=table.to_csv(index=False).encode("utf-8"),
                file_name=f"microclimate_anomalies_{variable}.csv",
                mime="text/csv",
                key="download_anomalies",
            )

    st.markdown('<div style="height:0.7rem;"></div>', unsafe_allow_html=True)
    if errors:
        with st.expander(
            f"Confirmed measurement errors excluded at load time ({len(errors)})",
            expanded=False,
        ):
            st.write(
                "These values violated physical limits, so they were set to missing "
                "before any statistics were calculated. This is different from a "
                "statistical outlier, which may be a genuine extreme."
            )
            error_table = pd.DataFrame(errors).rename(columns={
                "date": "Date", "variable": "Variable",
                "value": "Recorded value", "reason": "Reason",
            })
            error_table["Variable"] = error_table["Variable"].map(
                lambda key: VAR_META.get(key, {}).get("label", key)
            )
            st.dataframe(
                error_table, hide_index=True, width="stretch",
                column_config={
                    "Date": st.column_config.TextColumn("Date"),
                    "Recorded value": st.column_config.NumberColumn(format="%.2f"),
                },
            )
    else:
        st.caption(
            "No physically impossible values were recorded in this dataset. "
            "Statistical outliers above are plausible extremes unless external "
            "evidence shows otherwise."
        )


# ---------------------------------------------------------------------------
# PAGE 6 — Correlation analysis
# ---------------------------------------------------------------------------

def correlation_scatter(summary, first, second):
    """Scatter plot with a fitted least-squares line."""
    subset = summary["data"]
    first_meta = VAR_META[first]
    second_meta = VAR_META[second]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=subset[first],
        y=subset[second],
        mode="markers",
        name="Daily observations",
        marker=dict(
            size=6, color=first_meta["color"], opacity=0.45,
            line=dict(width=0),
        ),
        hovertemplate=(
            f"%{{x:.1f}} {first_meta['unit']}<br>"
            f"%{{y:.2f}} {second_meta['unit']}<extra></extra>"
        ),
    ))
    if subset[first].nunique() >= 2:
        slope, intercept = np.polyfit(subset[first], subset[second], 1)
        x_values = np.array([subset[first].min(), subset[first].max()])
        fig.add_trace(go.Scatter(
            x=x_values,
            y=slope * x_values + intercept,
            mode="lines",
            name="Least-squares fit",
            line=dict(color="#1F2933", width=2),
            hoverinfo="skip",
        ))
    return style_figure(
        fig, height=380,
        x_title=f"Daily {first_meta['label'].lower()} ({first_meta['unit']})",
        y_title=f"Daily {second_meta['label'].lower()} ({second_meta['unit']})",
        show_legend=False,
        hovermode="closest",
    )


def render_relationship_block(df, first, second):
    """Render metrics, scatter plot and interpretation for one variable pair."""
    summary = correlation_summary(df, first, second)
    if summary is None:
        st.info(
            "There are not enough paired, non-missing observations with variation "
            "to calculate a correlation for this relationship."
        )
        return

    first_meta = VAR_META[first]
    second_meta = VAR_META[second]
    render_stat_cards([
        (
            "Pearson r", f"{summary['r']:+.2f}",
            f"{strength_word(summary['r']).capitalize()} "
            f"{'positive' if summary['r'] >= 0 else 'negative'} association",
        ),
        (
            "R²", f"{summary['r'] ** 2:.2f}",
            "share of linear variation explained",
        ),
        (
            "p-value", fmt_p_value(summary["p"]),
            "significance of the Pearson coefficient",
        ),
        (
            "Paired observations", f"{summary['n']:,}",
            "days with both variables present",
        ),
    ])

    st.markdown('<div style="height:0.6rem;"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        chart_heading(
            f"Daily {first_meta['label'].lower()} vs {second_meta['label'].lower()}",
            f"{summary['n']:,} complete pairs · least-squares line shown",
        )
        st.plotly_chart(
            correlation_scatter(summary, first, second),
            use_container_width=True, theme=None, config=PLOT_CONFIG,
        )

    st.markdown(
        '<div class="mc-callout">'
        "<strong>How to read this:</strong> "
        + html.escape(relationship_interpretation(first, second, summary))
        + "</div>",
        unsafe_allow_html=True,
    )

    if first == "temperature" and second == "rainfall":
        rainy_summary = correlation_summary(
            df[df["rainfall"] >= 0.1].copy(), "temperature", "rainfall"
        )
        if rainy_summary is not None:
            st.caption(
                f"Rainy days only (at least 0.1 mm): n = {rainy_summary['n']:,}, "
                f"Pearson r = {rainy_summary['r']:+.2f}, "
                f"Spearman ρ = {rainy_summary['rho']:+.2f}."
            )
        else:
            st.caption("There are too few rainy days to calculate a rainy-days-only correlation.")
    st.caption(
        f"Spearman's rank coefficient for all days is "
        f"{summary['rho']:+.2f} (p = {fmt_p_value(summary['p_rho'])}), which tests a "
        "monotonic rather than strictly linear relationship. Missing pairs are excluded."
    )


def page_correlation():
    page_header(
        "Microclimate / Correlation",
        "Correlation analysis",
        "Measure how strongly temperature, humidity and rainfall move together — "
        "and understand what correlation can and cannot tell us.",
    )
    df, info = active_data()
    if df.empty:
        render_empty_state()
        return

    st.markdown(
        '<div class="mc-callout"><strong>Correlation does not imply causation.</strong> '
        "A correlation coefficient measures how closely two variables move together. "
        "It cannot show that one variable causes the other; both may respond to a "
        "third factor, or the relationship may be coincidental.</div>",
        unsafe_allow_html=True,
    )

    tabs = st.tabs([
        "Temperature and humidity",
        "Temperature and rainfall",
    ])
    with tabs[0]:
        render_relationship_block(df, "temperature", "humidity")
    with tabs[1]:
        render_relationship_block(df, "temperature", "rainfall")

    st.markdown('<div style="height:0.8rem;"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        chart_heading(
            "Correlation summary",
            "Pearson measures linear association; Spearman uses ranks",
        )
        rows = []
        for first, second, label in (
            ("temperature", "humidity", "Temperature vs humidity"),
            ("temperature", "rainfall", "Temperature vs rainfall"),
        ):
            summary = correlation_summary(df, first, second)
            if summary is None:
                continue
            rows.append({
                "Relationship": label,
                "Paired days": summary["n"],
                "Pearson r": summary["r"],
                "Pearson p": summary["p"],
                "Spearman ρ": summary["rho"],
                "Strength": strength_word(summary["r"]),
            })
        if rows:
            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                width="stretch",
                column_config={
                    "Paired days": st.column_config.NumberColumn(format="%d"),
                    "Pearson r": st.column_config.NumberColumn(format="%+.2f"),
                    "Pearson p": st.column_config.NumberColumn(format="%.4f"),
                    "Spearman ρ": st.column_config.NumberColumn(format="%+.2f"),
                },
            )
        else:
            st.info("Not enough paired observations to calculate correlations.")

    with st.expander("Understanding the statistics", expanded=False):
        st.markdown(
            "- **Pearson's r** ranges from −1 to +1. Values near +1 indicate a strong "
            "positive linear relationship; values near −1 a strong negative one; values "
            "near 0 little linear relationship.\n"
            "- **R²** is the square of Pearson's r and describes the share of variation "
            "in one variable associated with the other.\n"
            "- **p-value** estimates how surprising the observed association would be "
            "if there were no real relationship. p < 0.05 is often called "
            "statistically significant, but it is not proof of causation.\n"
            "- **Spearman's ρ** repeats the analysis using ranks, making it less "
            "sensitive to extreme values and nonlinear but monotonic patterns.\n"
            "- Rainfall is zero on most days, so temperature–rainfall correlation is "
            "strongly influenced by that large group of dry days."
        )
    st.caption("About this data: " + provenance_note(info))


# ---------------------------------------------------------------------------
# PAGE 7 — Data management
# ---------------------------------------------------------------------------

def api_retrieval_section():
    """Form and workflow for retrieving fresh NASA POWER observations."""
    st.markdown(
        "Retrieve daily temperature, humidity and precipitation from the **NASA POWER "
        "daily point API**. Requests are cached for six hours, and successful "
        "retrievals are saved locally for offline use."
    )
    st.caption(
        "Parameters: T2M (2 m air temperature, °C) · RH2M (2 m relative humidity, %) · "
        "PRECTOTCORR (corrected precipitation, mm/day). Daily data may lag a few days."
    )

    location_choice = st.selectbox(
        "Location",
        list(LOCATIONS) + ["Custom coordinates"],
        key="api_location",
        help="Choose a predefined UAE city or enter any latitude and longitude.",
    )

    custom = location_choice == "Custom coordinates"
    if custom:
        custom_columns = st.columns(3)
        custom_name = custom_columns[0].text_input(
            "Location label", value="Custom location", key="api_custom_name"
        )
        latitude = custom_columns[1].number_input(
            "Latitude", min_value=-90.0, max_value=90.0, value=25.2048,
            step=0.1, format="%.4f", key="api_latitude",
        )
        longitude = custom_columns[2].number_input(
            "Longitude", min_value=-180.0, max_value=180.0, value=55.2708,
            step=0.1, format="%.4f", key="api_longitude",
        )
        location_label = (custom_name or "Custom location").strip()
    else:
        latitude = LOCATIONS[location_choice]["lat"]
        longitude = LOCATIONS[location_choice]["lon"]
        location_label = LOCATIONS[location_choice]["label"]

    default_end = date.today() - timedelta(days=3)
    default_start = default_end - timedelta(days=730)

    with st.form("api_retrieval_form"):
        date_columns = st.columns(2)
        start_date = date_columns[0].date_input(
            "Start date", value=default_start, min_value=date(1981, 1, 1),
            max_value=date.today(), key="api_start_date",
        )
        end_date = date_columns[1].date_input(
            "End date", value=default_end, min_value=date(1981, 1, 1),
            max_value=date.today(), key="api_end_date",
        )
        submitted = st.form_submit_button(
            "Retrieve from NASA POWER", type="primary"
        )

    with st.expander("What NASA POWER provides", expanded=False):
        st.markdown(
            "- NASA POWER values are **gridded meteorological estimates** for the "
            "requested coordinate (MERRA-2 based), not direct readings from a nearby "
            "weather station.\n"
            "- Daily temperature and humidity are day-level values; precipitation is "
            "a daily total in millimetres.\n"
            "- Missing values are retained as missing, not as zero. Rainfall totals "
            "never treat a missing day as 0 mm.\n"
            "- Long ranges are split into one-year API requests. The application "
            "supports up to ten years per retrieval."
        )

    if not submitted:
        return

    if start_date > end_date:
        st.error("The start date must be on or before the end date.")
        return
    if (end_date - start_date).days > MAX_API_RANGE_DAYS:
        st.error(
            f"Please request no more than {MAX_API_RANGE_DAYS:,} days "
            "(about ten years) at a time."
        )
        return

    with st.status("Contacting NASA POWER", expanded=True) as status:
        st.write(
            f"Requesting data for {location_label} "
            f"({latitude:.4f}, {longitude:.4f}) from "
            f"{fmt_date(start_date)} to {fmt_date(end_date)}."
        )
        if not check_internet():
            status.update(label="No internet connection", state="error")
            st.error(
                "NASA POWER could not be reached. Check your internet connection, or "
                "continue offline with a saved dataset or the illustrative sample."
            )
            return

        try:
            raw = fetch_nasa_power(latitude, longitude, start_date, end_date)
        except DataRetrievalError as exc:
            status.update(label="Retrieval failed", state="error")
            st.error(str(exc))
            return

        st.write(f"Received {len(raw):,} daily records. Validating values…")
        clean, _ = apply_physical_checks(prepare_dataframe(raw))
        if clean.empty:
            status.update(label="No usable observations", state="error")
            st.error("The API response contained no usable observations.")
            return

        info = {
            "location": location_label,
            "latitude": float(latitude),
            "longitude": float(longitude),
            "source": "NASA POWER API",
            "badge": "api",
            "illustrative": False,
            "retrieved_at": datetime.now().isoformat(timespec="seconds"),
            "notes": (
                "Retrieved from the NASA POWER daily point API. Values are gridded "
                "meteorological estimates, not direct station measurements."
            ),
        }
        details = activate_dataset(clean, info)

        saved_path = None
        save_failed = None
        try:
            saved_path = save_dataset_to_disk(clean, details)
        except OSError as exc:
            save_failed = str(exc)

        status.update(
            label=f"Retrieved {len(clean):,} daily observations", state="complete"
        )

    message = f"NASA POWER data for {location_label} is now active."
    if saved_path is not None:
        message += f" A local copy was saved as saved_data/{saved_path.name}."
    if details.get("invalid_records"):
        message += (
            f" {len(details['invalid_records'])} physically impossible value(s) "
            "were excluded."
        )
    if save_failed:
        set_flash(
            "warning",
            message + f" The local copy could not be saved: {save_failed}",
        )
    else:
        set_flash("success", message)
    st.rerun()


def csv_upload_section():
    """Validate a user CSV and optionally activate and save it."""
    st.markdown(
        "Upload a CSV of daily observations. Column names are matched flexibly "
        "(for example `temp` or `T2M`, `rh` or `humidity`, `precip` or `rainfall`)."
    )

    with st.expander("Required columns and example file", expanded=False):
        st.markdown(
            "- **date** — any date format pandas can parse (ISO `YYYY-MM-DD` is safest)\n"
            "- **temperature** — daily mean temperature in °C\n"
            "- **humidity** — relative humidity in % (0–100)\n"
            "- **rainfall** — daily precipitation in mm (0 or greater)\n\n"
            "Optional columns `location`, `latitude` and `longitude` are used for "
            "labelling. Missing values can be left blank."
        )
        st.dataframe(
            pd.read_csv(io.BytesIO(template_csv_bytes())),
            hide_index=True, width="stretch",
        )
        download_columns = st.columns(2)
        download_columns[0].download_button(
            "Download CSV template",
            data=template_csv_bytes(),
            file_name="microclimate_template.csv",
            mime="text/csv",
            key="download_template",
        )
        if SAMPLE_PATH.exists():
            download_columns[1].download_button(
                "Download illustrative sample",
                data=SAMPLE_PATH.read_bytes(),
                file_name="weather_data.csv",
                mime="text/csv",
                key="download_sample_file",
            )

    uploaded = st.file_uploader(
        "Upload weather CSV", type=["csv"], key="csv_uploader",
        help="Maximum size 25 MB. The file is processed in memory.",
    )
    if uploaded is None:
        return

    payload = uploaded.getvalue()
    if len(payload) > 25 * 1024 * 1024:
        st.error("This file is larger than 25 MB. Please upload a smaller CSV.")
        return
    try:
        raw = pd.read_csv(io.BytesIO(payload))
    except UnicodeDecodeError:
        try:
            raw = pd.read_csv(io.BytesIO(payload), encoding="latin-1")
        except Exception as exc:
            st.error(f"Could not read this file as CSV: {exc}")
            return
    except pd.errors.EmptyDataError:
        st.error("This CSV is empty.")
        return
    except Exception as exc:
        st.error(f"Could not read this file as CSV: {exc}")
        return

    if raw.empty:
        st.error("This CSV has no data rows.")
        return

    clean, report = validate_uploaded_dataframe(raw)
    if clean is None:
        st.error(report.get("fatal", "The file could not be validated."))
        detected = report.get("detected_columns") or {}
        if detected:
            st.caption(
                "Detected columns: "
                + ", ".join(f"{key} ← {value}" for key, value in detected.items())
            )
        st.caption(
            "Rename your columns to include date, temperature, humidity and rainfall, "
            "or download the template above."
        )
        return

    if report["valid_rows"] == 0:
        st.error("No usable daily rows remain after validation.")
        return

    if report["invalid_records"]:
        st.warning(
            f"{len(report['invalid_records'])} physically impossible value(s) were "
            "found and will be treated as missing."
        )
    else:
        st.success(
            f"{report['valid_rows']:,} valid daily rows are ready to load."
        )

    with st.container(border=True):
        chart_heading(
            "Validation report",
            f"File: {uploaded.name} · {report['rows']:,} rows read",
        )
        notes = []
        if report["bad_dates"]:
            notes.append(f"{report['bad_dates']} row(s) had unreadable dates and were dropped.")
        if report["duplicates"]:
            notes.append(f"{report['duplicates']} duplicate date(s) were removed, keeping the last.")
        if report["empty_rows"]:
            notes.append(f"{report['empty_rows']} row(s) had no weather values and were removed.")
        for column, count in report["non_numeric"].items():
            notes.append(f"{count} non-numeric {column} value(s) were treated as missing.")
        for column, count in report["missing_values"].items():
            if count:
                notes.append(f"{VAR_META[column]['label']}: {count} missing value(s).")
        if report["invalid_records"]:
            example = report["invalid_records"][0]
            notes.append(
                f"{len(report['invalid_records'])} physically impossible value(s) "
                f"excluded, e.g. {VAR_META[example['variable']]['label'].lower()} of "
                f"{fmt_number(example['value'], 1)} on {fmt_date(example['date'])}."
            )
        if notes:
            for note in notes:
                st.write("- " + note)
        else:
            st.write("No validation issues found.")

        st.dataframe(
            clean.head(20),
            hide_index=True,
            width="stretch",
            column_config={
                "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
                "temperature": st.column_config.NumberColumn(
                    "Temperature (°C)", format="%.1f"
                ),
                "humidity": st.column_config.NumberColumn(
                    "Humidity (%)", format="%.1f"
                ),
                "rainfall": st.column_config.NumberColumn(
                    "Rainfall (mm)", format="%.2f"
                ),
            },
        )
        st.caption("Showing the first 20 clean rows.")

    action_columns = st.columns([1.2, 1.2, 2])
    save_copy = action_columns[0].checkbox(
        "Save a local copy", value=True, key="upload_save_copy",
        help="Stores the cleaned dataset in the saved_data folder for offline use.",
    )
    if action_columns[1].button("Use this dataset", type="primary", key="activate_upload"):
        suggested = report.get("suggested_location")
        fallback_name = Path(uploaded.name).stem.replace("_", " ").replace("-", " ").title()
        location_label = (suggested or fallback_name or "Uploaded dataset").strip()
        info = {
            "location": location_label,
            "latitude": report.get("latitude"),
            "longitude": report.get("longitude"),
            "source": "Uploaded CSV",
            "badge": "upload",
            "illustrative": False,
            "retrieved_at": datetime.now().isoformat(timespec="seconds"),
            "invalid_records": report["invalid_records"],
            "notes": f"Imported from {uploaded.name}.",
        }
        saved_path = None
        save_error = None
        if save_copy:
            try:
                saved_path = save_dataset_to_disk(clean, info)
            except OSError as exc:
                save_error = str(exc)
        activate_dataset(clean, info)
        message = f"Uploaded dataset '{location_label}' is now active."
        if saved_path is not None:
            message += f" A local copy was saved as saved_data/{saved_path.name}."
        if save_error:
            set_flash("warning", message + f" Local copy failed: {save_error}")
        else:
            set_flash("success", message)
        st.rerun()


def saved_datasets_section():
    """List, load and delete local saved datasets, plus the bundled sample."""
    st.markdown(
        "Saved datasets are stored as CSV files with JSON metadata in the "
        f"`{SAVED_DIR.name}` folder next to the application. They remain available "
        "without an internet connection."
    )
    saved = list_saved_datasets()
    if not saved:
        st.info(
            "No saved datasets yet. Retrieve NASA POWER data or upload a CSV — "
            "successful retrievals are stored here automatically."
        )
    else:
        labels = [
            f"{meta.get('location', 'Dataset')} · "
            f"{fmt_date(meta.get('start'))} – {fmt_date(meta.get('end'))} · "
            f"{meta.get('observations', 0):,} observations"
            for meta in saved
        ]
        index = st.selectbox(
            "Saved dataset", list(range(len(saved))),
            format_func=lambda position: labels[position],
            key="saved_dataset_picker",
        )
        meta = saved[index]
        context_strip([
            ("Location", html.escape(str(meta.get("location", "—")))),
            (
                "Period",
                f"{fmt_date(meta.get('start'))} – {fmt_date(meta.get('end'))}",
            ),
            ("Source", source_badge_html(meta)),
            (
                "Saved",
                fmt_date(meta.get("saved_at")) if meta.get("saved_at") else "—",
            ),
        ])
        st.caption(
            f"{meta.get('observations', 0):,} observations · "
            f"file: {Path(meta['_csv_path']).name}"
        )

        action_columns = st.columns([1.1, 1, 2])
        if action_columns[0].button(
            "Load selected dataset", type="primary", key="load_saved_dataset"
        ):
            frame, info = read_saved_dataset(meta)
            if frame is None or frame.empty:
                st.error("This saved file could not be read. It may be corrupted.")
            else:
                activate_dataset(frame, info)
                set_flash(
                    "success",
                    f"Loaded saved dataset '{meta.get('location', 'Dataset')}' "
                    "from local storage.",
                )
                st.rerun()

        confirm_delete = action_columns[1].checkbox(
            "Confirm delete", key="saved_delete_confirm",
            help="Both the CSV and its JSON metadata will be removed.",
        )
        if action_columns[1].button(
            "Delete files", disabled=not confirm_delete, key="delete_saved_dataset"
        ):
            delete_errors = []
            for path_key in ("_csv_path", "_meta_path"):
                try:
                    Path(meta[path_key]).unlink()
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    delete_errors.append(str(exc))
            if delete_errors:
                st.error("Could not delete every file: " + "; ".join(delete_errors))
            else:
                set_flash(
                    "success",
                    f"Deleted saved dataset '{meta.get('location', 'Dataset')}'.",
                )
                st.rerun()

    st.markdown('<div class="mc-rule"></div>', unsafe_allow_html=True)
    st.markdown("**Bundled illustrative sample**")
    st.caption(
        "Synthetic daily data for seven UAE locations from 2022 to 2024, generated "
        "for offline demonstration. It is clearly labelled and is not real weather."
    )
    locations = sample_locations()
    if not locations:
        st.warning(
            "The bundled sample file weather_data.csv is missing, so sample loading "
            "is unavailable. NASA POWER retrieval and CSV upload still work."
        )
        return

    sample_columns = st.columns([1.2, 1, 2])
    sample_choice = sample_columns[0].selectbox(
        "Sample location", locations, key="sample_location_picker"
    )
    if sample_columns[1].button(
        "Load sample dataset", type="primary", key="load_sample_dataset"
    ):
        rows, info = get_sample_location(sample_choice)
        if rows is None:
            st.error("That sample location could not be loaded.")
        else:
            activate_dataset(rows, info)
            set_flash(
                "info",
                f"Loaded the illustrative {sample_choice} sample. These are synthetic "
                "values, not real observations.",
            )
            st.rerun()


def viewer_export_section(df, info):
    """Interactive dataset viewer, downloads, and local-save control."""
    if df.empty:
        render_empty_state()
        return

    context_strip(dataset_context_items(info))
    st.markdown(
        f'<div class="mc-note"><strong>Data quality</strong> — '
        f"{html.escape(quality_text(df, info))}</div>",
        unsafe_allow_html=True,
    )
    st.markdown('<div style="height:0.6rem;"></div>', unsafe_allow_html=True)

    download_columns = st.columns(3)
    download_columns[0].download_button(
        "Download processed CSV",
        data=processed_csv_bytes(df, info),
        file_name=(
            f"microclimate_{safe_slug(info.get('location', 'dataset'))}_"
            f"{info.get('start', '')}_{info.get('end', '')}.csv"
        ),
        mime="text/csv",
        key="download_processed_csv",
    )
    download_columns[1].download_button(
        "Download analysis summary",
        data=build_summary_text(df, info).encode("utf-8"),
        file_name=(
            f"microclimate_summary_{safe_slug(info.get('location', 'dataset'))}.txt"
        ),
        mime="text/plain",
        key="download_summary",
    )
    if download_columns[2].button("Save a local copy", key="save_active_copy"):
        try:
            saved_path = save_dataset_to_disk(df, info)
            set_flash(
                "success",
                f"Saved a local copy as saved_data/{saved_path.name}.",
            )
        except OSError as exc:
            set_flash("error", f"Could not save a local copy: {exc}")
        st.rerun()

    with st.container(border=True):
        chart_heading(
            "Dataset viewer",
            f"{len(df):,} daily records · {fmt_date(info.get('start'))} – "
            f"{fmt_date(info.get('end'))}",
        )
        display = export_frame(df, info)
        st.dataframe(
            display,
            hide_index=True,
            height=420,
            width="stretch",
            column_config={
                "date": st.column_config.TextColumn("Date"),
                "location": st.column_config.TextColumn("Location"),
                "latitude": st.column_config.NumberColumn("Latitude", format="%.4f"),
                "longitude": st.column_config.NumberColumn("Longitude", format="%.4f"),
                "temperature": st.column_config.NumberColumn(
                    "Temperature (°C)", format="%.1f"
                ),
                "humidity": st.column_config.NumberColumn(
                    "Humidity (%)", format="%.1f"
                ),
                "rainfall": st.column_config.NumberColumn(
                    "Rainfall (mm)", format="%.2f"
                ),
                "data_source": st.column_config.TextColumn("Data source"),
            },
        )
        st.caption(
            "Blank weather cells are missing observations, not zeros. "
            "Sort or scroll the table using its column headers."
        )

    with st.expander("Dataset information and provenance", expanded=False):
        st.markdown(
            f"- **Location:** {info.get('location', '—')}\n"
            f"- **Coordinates:** {fmt_coords(info.get('latitude'), info.get('longitude'))}\n"
            f"- **Period:** {fmt_date(info.get('start'))} to {fmt_date(info.get('end'))}\n"
            f"- **Source:** {info.get('source', '—')}\n"
            f"- **Observations:** {int(info.get('observations', len(df))):,}\n"
            f"- **Retrieved / imported:** {info.get('retrieved_at') or '—'}\n"
            f"- **Notes:** {info.get('notes') or '—'}"
        )
        st.caption(provenance_note(info))
        missing = {
            VAR_META[column]["label"]: int(df[column].isna().sum())
            for column in NUMERIC_COLUMNS
        }
        st.write("Missing values: " + " · ".join(
            f"{label} {count}" for label, count in missing.items()
        ))
        errors = info.get("invalid_records") or []
        if errors:
            st.write(f"Physically impossible values excluded: {len(errors)}")
            st.dataframe(
                pd.DataFrame(errors).rename(columns={
                    "date": "Date", "variable": "Variable",
                    "value": "Recorded value", "reason": "Reason",
                }),
                hide_index=True, width="stretch",
                column_config={
                    "Recorded value": st.column_config.NumberColumn(format="%.2f"),
                },
            )


def page_data_management():
    page_header(
        "Microclimate / Data",
        "Data management",
        "Retrieve NASA POWER observations, import and validate your own CSV, "
        "manage offline copies, and export the active dataset.",
    )
    df, info = active_data()
    tabs = st.tabs([
        "NASA POWER retrieval",
        "CSV upload",
        "Saved datasets",
        "Viewer & export",
    ])
    with tabs[0]:
        api_retrieval_section()
    with tabs[1]:
        csv_upload_section()
    with tabs[2]:
        saved_datasets_section()
    with tabs[3]:
        viewer_export_section(df, info)


# ---------------------------------------------------------------------------
# Sidebar and application entry point
# ---------------------------------------------------------------------------

def render_sidebar():
    """Render branding, navigation and the active dataset summary."""
    info = st.session_state.get("dataset_info", {})
    observations = int(info.get("observations", 0))
    location = html.escape(str(info.get("location", "No dataset")))
    retrieved_line = ""
    if info.get("retrieved_at"):
        try:
            retrieved_line = (
                '<div class="mc-dataset-meta">Retrieved '
                f"{pd.Timestamp(info['retrieved_at']).strftime('%d %b %Y, %H:%M')}"
                "</div>"
            )
        except (ValueError, TypeError):
            retrieved_line = ""

    card = textwrap.dedent(f"""\
        <div class="mc-dataset-card">
            {source_badge_html(info)}
            <div class="mc-dataset-loc">{location}</div>
            <div class="mc-dataset-meta">{fmt_date(info.get('start'))} – {fmt_date(info.get('end'))}</div>
            <div class="mc-dataset-meta">{observations:,} daily observations</div>
            {retrieved_line}
        </div>
    """)

    with st.sidebar:
        st.markdown(
            textwrap.dedent("""\
                <div class="mc-brand">
                    <div class="mc-brand-mark">M</div>
                    <div>
                        <div class="mc-brand-name">MicroClimate</div>
                        <div class="mc-brand-tag">Local climate analysis</div>
                    </div>
                </div>
            """),
            unsafe_allow_html=True,
        )
        st.markdown('<div class="mc-sidebar-label">Workspace</div>', unsafe_allow_html=True)
        navigation = st.radio(
            "Navigation", PAGES, label_visibility="collapsed", key="navigation"
        )
        st.markdown('<div class="mc-sidebar-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="mc-sidebar-label">Active dataset</div>', unsafe_allow_html=True)
        st.markdown(card, unsafe_allow_html=True)
        st.markdown('<div class="mc-sidebar-divider"></div>', unsafe_allow_html=True)
        st.caption(
            "NASA POWER values are gridded meteorological estimates, not direct "
            "station measurements."
        )
        st.markdown(
            '<div class="mc-sidebar-foot">MicroClimate v1.0<br>'
            "Grade 11 Computer Science capstone<br>"
            "Climate data: NASA POWER</div>",
            unsafe_allow_html=True,
        )
    return navigation


def main():
    st.set_page_config(
        page_title="MicroClimate — Local Climate Analysis",
        layout="wide",
        initial_sidebar_state="auto",
    )
    inject_styles()
    ensure_active_dataset()
    navigation = render_sidebar()

    pages = {
        "Overview": page_overview,
        "Weather trends": page_trends,
        "Location comparison": page_comparison,
        "Seasonal analysis": page_seasonal,
        "Anomaly detection": page_anomalies,
        "Correlation analysis": page_correlation,
        "Data management": page_data_management,
    }
    pages.get(navigation, page_overview)()


if __name__ == "__main__":
    main()
