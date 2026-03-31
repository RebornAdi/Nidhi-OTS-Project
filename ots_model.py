import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    classification_report,
    roc_auc_score, f1_score, precision_score, recall_score,
)
from xgboost import XGBClassifier

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

FEATURE_COLS = [
    "acwr", "load_spike",
    "perf_deviation_run", "perf_deviation_str",
    "recovery_score", "sleep_deficit",
    "hr_elevation", "wellness_drop",
    "monotony", "strain",
]

LABEL_COL = "ots_label"
GROUP_COL = "recruit_id"


# ---------------- RISK ----------------
def compute_risk_score(proba: float) -> dict:
    score = round(proba * 100, 1)
    if proba >= 0.65:
        level = "HIGH"
    elif proba >= 0.35:
        level = "MODERATE"
    else:
        level = "LOW"
    return {"score": score, "level": level, "probability": round(proba, 4)}


# ---------------- ADVANCED RECOMMENDATIONS ----------------
def generate_recommendation(risk_level: str, f: dict) -> str:
    recs = []

    acwr = f.get("acwr", 1.0)
    recovery = f.get("recovery_score", 80)
    sleep_def = f.get("sleep_deficit", 0)
    hr = f.get("hr_elevation", 0)
    monotony = f.get("monotony", 1.0)
    strain = f.get("strain", 0)
    run_dev = f.get("perf_deviation_run", 0)
    str_dev = f.get("perf_deviation_str", 0)

    if acwr > 1.5:
        recs.append("Critical load spike. Reduce load by 40%.")
    elif acwr > 1.3:
        recs.append("Load high. Reduce intensity 15–20%.")

    if recovery < 50:
        recs.append("Poor recovery. Add 2 rest days.")
    elif recovery < 65:
        recs.append("Moderate recovery. Add light sessions.")

    if sleep_def > 1.5:
        recs.append("Severe sleep deficit. Enforce sleep protocol.")
    elif sleep_def > 0.5:
        recs.append("Mild sleep deficit. Improve sleep quality.")

    if hr > 10:
        recs.append("High resting HR. Possible fatigue.")
    elif hr > 5:
        recs.append("Slight HR rise. Monitor recovery.")

    if run_dev > 1:
        recs.append("Running performance declining.")
    if str_dev > 1:
        recs.append("Strength dropping.")

    if monotony > 2:
        recs.append("High monotony. Add training variation.")

    if strain > 6000:
        recs.append("High strain. Schedule deload week.")

    if not recs:
        recs.append("Training optimal. Continue plan.")

    prefix = {
        "HIGH": "🔴 HIGH RISK: ",
        "MODERATE": "🟡 MODERATE: ",
        "LOW": "🟢 LOW RISK: "
    }[risk_level]

    return prefix + " ".join(recs)


# ---------------- MODEL ----------------
def _build_pipeline(pos_weight):
    xgb = XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        reg_alpha=0.5,
        min_child_weight=5,
        max_delta_step=1,
        scale_pos_weight=pos_weight,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", xgb),
    ])


# ---------------- TRAIN ----------------
def train(feat_path="data/features.csv"):
    df = pd.read_csv(feat_path)

    X = df[FEATURE_COLS].values
    y = df[LABEL_COL].values
    groups = df[GROUP_COL].values

    pos_weight = (y == 0).sum() / max((y == 1).sum(), 1)

    base = _build_pipeline(pos_weight)

    model = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    model.fit(X, y)

    cv = StratifiedGroupKFold(n_splits=5)
    eval_model = _build_pipeline(pos_weight)

    y_proba = cross_val_predict(
        eval_model, X, y,
        groups=groups,
        cv=cv,
        method="predict_proba"
    )[:, 1]

    y_pred = (y_proba >= 0.4).astype(int)

    print("\n===== MODEL EVALUATION =====")
    print(classification_report(y, y_pred))
    print("ROC-AUC:", roc_auc_score(y, y_proba))
    print("F1:", f1_score(y, y_pred))
    print("Precision:", precision_score(y, y_pred))
    print("Recall:", recall_score(y, y_pred))

    joblib.dump(model, "models/ots_classifier.pkl")

    return model


def load_model():
    return joblib.load("models/ots_classifier.pkl")


# ---------------- PREDICT ----------------
def predict_recruit(model, feature_dict):
    X = np.array([[feature_dict[c] for c in FEATURE_COLS]])
    proba = float(model.predict_proba(X)[0, 1])

    risk = compute_risk_score(proba)
    risk["recommendation"] = generate_recommendation(risk["level"], feature_dict)
    risk["feature_importances"] = {c: 10 for c in FEATURE_COLS}

    return risk