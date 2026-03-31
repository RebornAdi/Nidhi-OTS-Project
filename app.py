from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
import os

from ots_model import load_model, predict_recruit
from feature_engineering import save_features

app = Flask(__name__, static_folder="static")
CORS(app)

MODEL = None
RAW_DF = None
FEAT_DF = None

FEATURE_COLS = [
    "acwr", "load_spike",
    "perf_deviation_run", "perf_deviation_str",
    "recovery_score", "sleep_deficit",
    "hr_elevation", "wellness_drop",
    "monotony", "strain",
]

# -------- CLEAN FUNCTION (fix float32 issue) --------
def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [clean(v) for v in obj]
    elif hasattr(obj, "item"):  # numpy types
        return obj.item()
    else:
        return obj


# -------- BOOTSTRAP --------
def _bootstrap():
    global MODEL, RAW_DF, FEAT_DF

    if not os.path.exists("data/recruits_raw.csv"):
        from data_generator import generate_dataset
        RAW_DF = generate_dataset()
    else:
        RAW_DF = pd.read_csv("data/recruits_raw.csv")

    if not os.path.exists("data/features.csv"):
        FEAT_DF = save_features(RAW_DF)
    else:
        FEAT_DF = pd.read_csv("data/features.csv")

    if not os.path.exists("models/ots_classifier.pkl"):
        from ots_model import train
        MODEL = train("data/features.csv")
    else:
        MODEL = load_model()

    print("✅ Backend Ready")


def _latest_features(recruit_id):
    subset = FEAT_DF[FEAT_DF["recruit_id"] == recruit_id]
    if subset.empty:
        return None
    latest = subset.sort_values("day").iloc[-1]
    return latest[FEATURE_COLS].to_dict()


# -------- ROUTES --------

@app.route("/")
def index():
    return send_from_directory("static", "dashboard.html")


@app.route("/api/recruits")
def get_recruits():
    results = []
    ids = sorted(FEAT_DF["recruit_id"].unique())

    for rid in ids:
        feats = _latest_features(rid)
        if feats is None:
            continue

        pred = predict_recruit(MODEL, feats)

        results.append({
            "recruit_id": int(rid),
            "name": f"Recruit {rid:03d}",
            "unit": f"Platoon {(rid % 4) + 1}",
            "risk_level": pred["level"],
            "risk_score": pred["score"],
            "acwr": feats["acwr"],
            "recovery": feats["recovery_score"],
        })

    return jsonify(clean(results))


@app.route("/api/recruit/<int:rid>")
def get_recruit(rid):
    feats = _latest_features(rid)
    if feats is None:
        return jsonify({"error": "Not found"}), 404

    pred = predict_recruit(MODEL, feats)

    raw_latest = (
        RAW_DF[RAW_DF["recruit_id"] == rid]
        .sort_values("day")
        .iloc[-1]
    )

    response = {
        "recruit_id": rid,
        "name": f"Recruit {rid:03d}",
        "unit": f"Platoon {(rid % 4) + 1}",
        "risk_level": pred["level"],
        "risk_score": pred["score"],
        "probability": pred["probability"],
        "recommendation": pred["recommendation"],
        "features": feats,
        "latest_metrics": {
            "run_time_min": raw_latest["run_time_min"],
            "strength_score": raw_latest["strength_score"],
            "resting_hr": raw_latest["resting_hr"],
            "sleep_hours": raw_latest["sleep_hours"],
            "wellness_score": raw_latest["wellness_score"],
        },
        "feature_importances": pred["feature_importances"],
    }

    return jsonify(clean(response))


@app.route("/api/stats")
def stats():
    ids = sorted(FEAT_DF["recruit_id"].unique())
    counts = {"HIGH": 0, "MODERATE": 0, "LOW": 0}
    acwr_values = []

    for rid in ids:
        feats = _latest_features(rid)
        if feats is None:
            continue
        pred = predict_recruit(MODEL, feats)
        counts[pred["level"]] += 1
        acwr_values.append(feats["acwr"])

    avg_acwr = float(np.mean(acwr_values)) if acwr_values else 0.0

    return jsonify(clean({
        "total_recruits": len(ids),
        "risk_counts": counts,
        "avg_acwr": avg_acwr,
    }))


@app.route("/api/recruit/<int:rid>/history")
def get_history(rid):
    raw_r = RAW_DF[RAW_DF["recruit_id"] == rid].sort_values("day")

    if raw_r.empty:
        return jsonify([])

    weekly = (raw_r.groupby("week")
              .agg(training_load=("training_load","sum"),
                   run_time=("run_time_min","mean"),
                   strength=("strength_score","mean"))
              .reset_index())

    return jsonify(clean(weekly.to_dict(orient="records")))


# -------- RUN --------

if __name__ == "__main__":
    _bootstrap()
    app.run(debug=True, port=5000)