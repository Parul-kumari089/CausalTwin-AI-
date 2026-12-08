"""Step 2: failure prediction model."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

from .data import BASE

FEATURES = BASE + ["temp_diff", "power", "strain"]


def train(df):
    xtr, xte, ytr, yte = train_test_split(
        df[FEATURES], df["failure"], test_size=0.25, stratify=df["failure"], random_state=42)
    model = RandomForestClassifier(n_estimators=150, min_samples_leaf=3,
                                   random_state=42, n_jobs=-1).fit(xtr, ytr)
    p = model.predict_proba(xte)[:, 1]
    pred = (p >= 0.5).astype(int)
    metrics = {"Precision": precision_score(yte, pred, zero_division=0),
               "Recall": recall_score(yte, pred), "F1": f1_score(yte, pred),
               "ROC AUC": roc_auc_score(yte, p), "PR AUC": average_precision_score(yte, p)}
    return model, metrics


def risk(model, rows):
    return model.predict_proba(rows[FEATURES])[:, 1]


def tree_spread(model, row):
    """Disagreement between trees: low spread means a more stable estimate."""
    x = row[FEATURES].to_numpy()
    return float(np.std([t.predict_proba(x)[0, 1] for t in model.estimators_]))
