
import sys, os
print("\n" + "="*55)
print("  OTS DETECTION SYSTEM — Full Pipeline")
print("="*55 + "\n")
print("[1/5] Generating recruit training data…")
from data_generator import generate_dataset
raw = generate_dataset()
print("\n[2/5] Engineering features…")
from feature_engineering import save_features
feat = save_features(raw)
print("\n[3/5] Training XGBoost model…")
from ots_model import train
model = train("data/features.csv")
print("\n[4/5] Running comparative evaluation…")
from evaluate import run_evaluation
run_evaluation()
print("\n[5/5] Starting web dashboard…")
print("      Open http://localhost:5000 in your browser")
print("      Press Ctrl+C to stop\n")
from app import app, _bootstrap
_bootstrap()
app.run(debug=False, host="0.0.0.0", port=5000)