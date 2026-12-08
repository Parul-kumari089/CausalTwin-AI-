"""Step 4: what-if simulator, smallest intervention, confidence and explanation."""
from itertools import combinations

import numpy as np
import pandas as pd

from .data import add_features
from .model import risk, tree_spread

CONTROLS = {"torque": "Torque (Nm)", "rpm": "Rotational speed (rpm)",
            "tool_wear": "Tool wear (min)", "process_temp": "Process temperature (K)"}
STEPS = [1, 2, 3, 5, 7, 10, 15, 20, 25, 30]


def fit_rpm_slope(df):
    """How rpm responds to torque (edge torque -> rpm)."""
    return float(np.polyfit(df["torque"], df["rpm"], 1)[0])


def intervene(row, changes, slope, df):
    """do(variable = value), then update the variables downstream of it."""
    new = row.copy()
    for var, val in changes.items():
        new[var] = val
    if "torque" in changes and "rpm" not in changes:
        new["rpm"] = row["rpm"] + slope * (new["torque"] - row["torque"])
    for v in ("torque", "rpm", "tool_wear", "process_temp"):
        new[v] = new[v].clip(df[v].min(), df[v].max())
    return add_features(new)


def _candidates(row):
    out = []
    for var in ("torque", "rpm", "process_temp"):
        base = float(row[var].iloc[0])
        steps = STEPS if var != "process_temp" else [0.25, 0.5, 0.75, 1]
        for pct in steps:
            for sign in (-1, 1):
                out.append((var, base * (1 + sign * pct / 100), sign * pct, float(pct)))
    if float(row["tool_wear"].iloc[0]) > 0:
        # Tool replacement is one maintenance action with a fixed cost score of 12.
        out.append(("tool_wear", 0.0, -100, 12.0))
    return out


def recommend(model, row, slope, df, target=0.2):
    """Smallest single change (else pair) that brings risk under target."""
    before = float(risk(model, row)[0])
    cands = _candidates(row)
    for size in (1, 2):
        sets = [c for c in combinations(cands, size) if len({x[0] for x in c}) == size]
        rows = pd.concat([intervene(row, {x[0]: x[1] for x in s}, slope, df) for s in sets],
                         ignore_index=True)
        p = risk(model, rows)
        res = [{"actions": s, "after": float(p[i]), "cost": sum(x[3] for x in s),
                "row": rows.iloc[[i]]} for i, s in enumerate(sets)]
        good = [r for r in res if r["after"] <= target]
        if good:
            ranked = sorted(good, key=lambda r: (r["cost"], r["after"]))
            return before, ranked[:5], True
    return before, sorted(res, key=lambda r: r["after"])[:5], False


def describe(actions):
    parts = []
    for var, val, pct, _ in actions:
        if var == "tool_wear":
            parts.append("Replace the tool")
        else:
            word = "Increase" if pct > 0 else "Reduce"
            parts.append(f"{word} {CONTROLS[var]} by {abs(pct)}% (to {val:.1f})")
    return " and ".join(parts)


def confidence(model, row, df):
    """Heuristic label from tree agreement and closeness to the training data."""
    spread = tree_spread(model, row)
    near = np.ones(len(df), bool)
    for v in ("torque", "rpm", "tool_wear"):
        near &= (df[v] - row[v].iloc[0]).abs().to_numpy() <= 0.5 * df[v].std()
    support = int(near.sum())
    if spread < 0.15 and support >= 50:
        label = "High"
    elif spread < 0.3 and support >= 10:
        label = "Medium"
    else:
        label = "Low"
    return label, spread, support


def explain(row, df):
    """Which readings are unusual compared with healthy machines."""
    ok = df[df["failure"] == 0]
    out = []
    for v in ("torque", "rpm", "tool_wear", "temp_diff", "power", "strain"):
        pct = float((ok[v] < row[v].iloc[0]).mean() * 100)
        if pct >= 90 or pct <= 10:
            side = "high" if pct >= 90 else "low"
            out.append(f"{v} is unusually {side} ({row[v].iloc[0]:.1f}; "
                       f"healthy median {ok[v].median():.1f})")
    return out or ["No single reading is far outside the healthy range."]
