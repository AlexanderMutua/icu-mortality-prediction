"""Load and clean the MIMIC-II clinical dataset."""
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

DATA_URL = "https://physionet.org/files/mimic2-iaccd/1.0/full_cohort_data.csv"
TARGET = "icu_exp_flg"

# Known only after the outcome, or recorded across the whole stay.
OUTCOME_COLUMNS = ["hosp_exp_flg", "day_28_flg", "mort_day_censored", "censor_flg"]
LATER_COLUMNS = ["icu_los_day", "hospital_los_day", "abg_count", "aline_flg"]
TEXT_COLUMNS = ["service_unit", "day_icu_intime"]

# Values outside these ranges are treated as missing, following the dissertation.
VALID_RANGES = {
    "weight_first": (20, 400), "bmi": (10, 50), "map_1st": (30, 130), "hr_1st": (30, 150),
    "temp_1st": (75, 130), "spo2_1st": (60, 100), "wbc_first": (0.01, 90),
    "hgb_first": (1, 30), "platelet_first": (1, 700), "sodium_first": (100, 170),
    "potassium_first": (1, 12), "tco2_first": (1, 80), "chloride_first": (50, 160),
    "bun_first": (0.1, 300), "creatinine_first": (0.01, 40), "po2_first": (10, 700),
    "pco2_first": (10, 110), "iv_day_1": (0, 8000),
}


def download(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(DATA_URL, path)


def load(path):
    """Read the CSV and mark implausible values, including zero-filled gaps, as missing."""
    frame = pd.read_csv(path)
    for column, (low, high) in VALID_RANGES.items():
        frame[column] = frame[column].astype(float).where(frame[column].between(low, high))
    return frame


def features(frame, kind):
    """Return the inputs for `kind`: 'dissertation' (all columns) or 'first_day'."""
    drop = [TARGET, *TEXT_COLUMNS]
    if kind == "first_day":
        drop += OUTCOME_COLUMNS + LATER_COLUMNS
    elif kind != "dissertation":
        raise ValueError(f"Unknown feature set: {kind}")
    selected = frame.drop(columns=drop)
    return selected.loc[:, selected.nunique() > 1].astype(np.float64)
