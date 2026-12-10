import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_JSON = BASE_DIR / "models" / "sample_house.json"
XTEST_CSV = BASE_DIR / "models" / "X_test.csv"
XTEST_PKL = BASE_DIR / "models" / "X_test.pkl"


def to_jsonable(value):
    """Convert pandas/numpy values into JSON-safe Python types."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        if not np.isfinite(value):
            return None
        return float(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if hasattr(value, "item"):
        try:
            return to_jsonable(value.item())
        except Exception:
            return str(value)
    return value


def load_sample():
    if SAMPLE_JSON.exists():
        sample = json.loads(SAMPLE_JSON.read_text(encoding="utf-8"))
        source = SAMPLE_JSON.name
    elif XTEST_CSV.exists():
        sample = {
            k: to_jsonable(v)
            for k, v in pd.read_csv(XTEST_CSV).iloc[0].to_dict().items()
        }
        source = XTEST_CSV.name
    else:
        import joblib

        X_test = joblib.load(XTEST_PKL)
        sample = {k: to_jsonable(v) for k, v in X_test.iloc[0].to_dict().items()}
        source = XTEST_PKL.name

    return sample, source


sample, source = load_sample()

print("Sample source:", source)
print("Sample type:", type(sample))
print("Number of features:", len(sample))

try:
    response = requests.post("http://127.0.0.1:8000/predict", json=sample, timeout=30)
except requests.exceptions.ConnectionError:
    raise SystemExit(
        "Could not connect to http://127.0.0.1:8000. "
        "Start the API first with: uvicorn main:app --reload"
    )

print("Status:", response.status_code)
try:
    print("Response:", response.json())
except Exception:
    print("Response:", response.text)
