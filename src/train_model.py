"""
train_model.py
--------------
Trains three models for the Lab Workflow Optimizer:

  1. XGBoost Regressor     — predicts processing time in hours
  2. Random Forest          — recommends optimal instrument for a batch
  3. Rule-based analyser    — flags instruments by utilisation threshold (saved as JSON config)

All trained models are saved to models/ using joblib.
Feature encoders are saved alongside each model so the API can load them independently.

Usage:
  python3 src/train_model.py
"""

import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score, classification_report, accuracy_score)
from xgboost import XGBRegressor

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_PATH   = Path("data/synthetic/lab_schedules.csv")
MODELS_DIR  = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

# ── Instrument definitions (duplicated here to keep train_model.py self-contained) ──
INSTRUMENTS = {
    "INST_01": {"type": "DNBSEQ-G400",   "capacity": 96,  "age": 1},
    "INST_02": {"type": "DNBSEQ-G400",   "capacity": 96,  "age": 2},
    "INST_03": {"type": "DNBSEQ-T7",     "capacity": 192, "age": 1},
    "INST_04": {"type": "DNBSEQ-T7",     "capacity": 192, "age": 2},
    "INST_05": {"type": "MGISEQ-2000",   "capacity": 64,  "age": 2},
    "INST_06": {"type": "MGISEQ-2000",   "capacity": 64,  "age": 3},
    "INST_07": {"type": "DNBSEQ-E25",    "capacity": 48,  "age": 1},
    "INST_08": {"type": "DNBSEQ-E25",    "capacity": 48,  "age": 3},
}

# ── Load data ──────────────────────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"  Rows: {len(df)}  |  Columns: {len(df.columns)}")

# ══════════════════════════════════════════════════════════════════════════════
# MODEL 1 — XGBoost Regressor: Predict processing time
# ══════════════════════════════════════════════════════════════════════════════
print("\n--- Model 1: Processing Time Predictor (XGBoost Regressor) ---")

reg_features = [
    "instrument_type",
    "instrument_age",
    "instrument_capacity",
    "test_type",
    "sample_count",
    "operator_shift",
    "operator_experienced",
    "queue_depth",
    "utilisation_pct",
]
reg_target = "actual_duration_hrs"

df_reg = df[reg_features + [reg_target]].copy()

reg_encoders = {}
for col in ["instrument_type", "test_type", "operator_shift"]:
    le = LabelEncoder()
    df_reg[col] = le.fit_transform(df_reg[col])
    reg_encoders[col] = le

X_reg = df_reg[reg_features]
y_reg = df_reg[reg_target]

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

reg_model = XGBRegressor(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=0,
)
reg_model.fit(X_train_r, y_train_r)

y_pred_r = reg_model.predict(X_test_r)
mae  = mean_absolute_error(y_test_r, y_pred_r)
rmse = np.sqrt(mean_squared_error(y_test_r, y_pred_r))
r2   = r2_score(y_test_r, y_pred_r)

print(f"  MAE:  {mae:.2f} hrs")
print(f"  RMSE: {rmse:.2f} hrs")
print(f"  R2:   {r2:.3f}")

joblib.dump(reg_model,    MODELS_DIR / "processing_time_predictor.pkl")
joblib.dump(reg_encoders, MODELS_DIR / "processing_time_encoders.pkl")
print("  Saved: processing_time_predictor.pkl + processing_time_encoders.pkl")

# ══════════════════════════════════════════════════════════════════════════════
# MODEL 2 — Random Forest Classifier: Recommend optimal instrument
# ══════════════════════════════════════════════════════════════════════════════
print("\n--- Model 2: Instrument Recommender (Random Forest Classifier) ---")

clf_features = [
    "test_type",
    "sample_count",
    "operator_shift",
    "queue_depth",
    "utilisation_pct",
    "operator_experienced",
]
clf_target = "instrument_id"

df_clf = df[clf_features + [clf_target]].copy()

clf_encoders = {}
for col in ["test_type", "operator_shift"]:
    le = LabelEncoder()
    df_clf[col] = le.fit_transform(df_clf[col])
    clf_encoders[col] = le

target_encoder = LabelEncoder()
df_clf[clf_target] = target_encoder.fit_transform(df_clf[clf_target])
clf_encoders["instrument_id_target"] = target_encoder

X_clf = df_clf[clf_features]
y_clf = df_clf[clf_target]

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42
)

clf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42,
    n_jobs=-1,
)
clf_model.fit(X_train_c, y_train_c)

y_pred_c = clf_model.predict(X_test_c)
accuracy = accuracy_score(y_test_c, y_pred_c)
print(f"  Accuracy: {accuracy*100:.1f}%")
print("\n  Per-instrument classification report:")
print(classification_report(
    y_test_c, y_pred_c,
    target_names=target_encoder.classes_,
    zero_division=0
))

joblib.dump(clf_model,    MODELS_DIR / "instrument_recommender.pkl")
joblib.dump(clf_encoders, MODELS_DIR / "instrument_recommender_encoders.pkl")
print("  Saved: instrument_recommender.pkl + instrument_recommender_encoders.pkl")

# ══════════════════════════════════════════════════════════════════════════════
# MODEL 3 — Rule-based Utilisation Analyser (JSON config)
# ══════════════════════════════════════════════════════════════════════════════
print("\n--- Model 3: Utilisation Analyser (Rule-based, JSON config) ---")

utilisation_stats = (
    df.groupby("instrument_id")["utilisation_pct"]
    .agg(["mean", "max", "min", "count"])
    .round(1)
    .reset_index()
)
utilisation_stats.columns = ["instrument_id", "avg_utilisation", "max_utilisation",
                              "min_utilisation", "total_runs"]

def classify_utilisation(avg_pct):
    if avg_pct >= 80:
        return "OVERLOADED"
    elif avg_pct >= 40:
        return "OPTIMAL"
    else:
        return "UNDERUTILISED"

utilisation_stats["status"] = utilisation_stats["avg_utilisation"].apply(classify_utilisation)

# Add instrument metadata directly from the dictionary defined above
utilisation_stats["instrument_type"]     = utilisation_stats["instrument_id"].map(
    lambda x: INSTRUMENTS[x]["type"])
utilisation_stats["instrument_capacity"] = utilisation_stats["instrument_id"].map(
    lambda x: INSTRUMENTS[x]["capacity"])

config = {
    "thresholds": {
        "overloaded":    80,
        "optimal_min":   40,
        "underutilised": 40,
    },
    "instrument_stats": utilisation_stats.to_dict(orient="records"),
}

config_path = MODELS_DIR / "utilisation_config.json"
with open(config_path, "w") as f:
    json.dump(config, f, indent=2)

print("  Utilisation summary:")
print(utilisation_stats[["instrument_id", "instrument_type",
                          "avg_utilisation", "status"]].to_string(index=False))
print(f"\n  Saved: utilisation_config.json")

# ── Final summary ──────────────────────────────────────────────────────────────
print("\n========================================")
print("All models trained and saved.")
print(f"  Processing Time Predictor  — MAE: {mae:.2f} hrs, R2: {r2:.3f}")
print(f"  Instrument Recommender     — Accuracy: {accuracy*100:.1f}%")
print(f"  Utilisation Analyser       — Rule-based config saved")
print("========================================")
