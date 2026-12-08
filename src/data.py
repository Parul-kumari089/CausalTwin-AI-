"""Step 1: load, check and prepare data."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data" / "raw" / "ai4i2020.csv"

RENAME = {
    "Air temperature [K]": "air_temp", "Process temperature [K]": "process_temp",
    "Rotational speed [rpm]": "rpm", "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear", "Type": "type", "Machine failure": "failure",
}
BASE = ["air_temp", "process_temp", "rpm", "torque", "tool_wear", "type_code"]


def make_demo_data(n=10000, seed=42):
    """SIMULATED fallback that imitates the AI4I 2020 design. Not the real dataset."""
    r = np.random.default_rng(seed)
    kind = r.choice(["L", "M", "H"], n, p=[0.6, 0.3, 0.1])
    air = r.normal(300, 2, n)
    proc = air + r.normal(10, 1, n)
    torque = r.normal(40, 10, n).clip(4, 77)
    rpm = (1540 - 8 * (torque - 40) + r.normal(0, 130, n)).clip(1170, 2900)
    wear = r.uniform(0, 250, n)
    power = torque * rpm * 2 * np.pi / 60
    limit = pd.Series(kind).map({"L": 11000, "M": 12000, "H": 13000}).to_numpy()
    fail = (((proc - air < 8.6) & (rpm < 1380)) | (power < 3500) | (power > 9000)
            | (wear * torque > limit) | ((wear > 200) & (r.random(n) < 0.08))
            | (r.random(n) < 0.001))
    return pd.DataFrame({"Type": kind, "Air temperature [K]": air,
                         "Process temperature [K]": proc, "Rotational speed [rpm]": rpm,
                         "Torque [Nm]": torque, "Tool wear [min]": wear,
                         "Machine failure": fail.astype(int)})


def add_features(df):
    """Physics-based variables computed from the base readings."""
    df = df.copy()
    df["temp_diff"] = df["process_temp"] - df["air_temp"]
    df["power"] = df["torque"] * df["rpm"] * 2 * np.pi / 60
    df["strain"] = df["tool_wear"] * df["torque"]
    return df


def load_data():
    """Returns (dataframe, is_real)."""
    real = REAL.exists()
    raw = pd.read_csv(REAL) if real else make_demo_data()
    missing = [c for c in RENAME if c not in raw.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")
    df = raw[list(RENAME)].rename(columns=RENAME).dropna().drop_duplicates()
    df["type_code"] = df["type"].map({"L": 0, "M": 1, "H": 2})
    df = add_features(df).reset_index(drop=True)
    return df, real
