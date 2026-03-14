"""
api/app.py
----------
FastAPI backend for the Lab Workflow Optimizer.
Serves predictions from three models:

  POST /predict-processing-time  — XGBoost processing time regression
  POST /recommend-instrument     — Random Forest instrument recommendation
  GET  /utilisation-status       — Rule-based utilisation analysis
  GET  /valid-inputs             — Valid dropdown values for the dashboard
  GET  /health                   — Health check

Run with:
  uvicorn api.app:app --reload --port 8002
"""

import json
import joblib
import numpy as np
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── App setup ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Lab Workflow Optimizer API",
    description="AI-driven instrument scheduling and TAT intelligence for NGS laboratories",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Paths ──────────────────────────────────────────────────────────────────────
MODELS_DIR = Path("models")

# ── Instrument metadata (mirrors generate_data.py) ────────────────────────────
INSTRUMENTS = {
    "INST_01": {"type": "DNBSEQ-G400",  "capacity": 96,  "age": 1},
    "INST_02": {"type": "DNBSEQ-G400",  "capacity": 96,  "age": 2},
    "INST_03": {"type": "DNBSEQ-T7",    "capacity": 192, "age": 1},
    "INST_04": {"type": "DNBSEQ-T7",    "capacity": 192, "age": 2},
    "INST_05": {"type": "MGISEQ-2000",  "capacity": 64,  "age": 2},
    "INST_06": {"type": "MGISEQ-2000",  "capacity": 64,  "age": 3},
    "INST_07": {"type": "DNBSEQ-E25",   "capacity": 48,  "age": 1},
    "INST_08": {"type": "DNBSEQ-E25",   "capacity": 48,  "age": 3},
}

VALID_TEST_TYPES = ["WGS", "WES", "RNA-Seq", "Targeted-Panel", "CNV-Analysis", "Methylation"]
VALID_SHIFTS     = ["morning", "afternoon", "night"]

# ── Load models at startup ─────────────────────────────────────────────────────
print("Loading models...")

reg_model    = joblib.load(MODELS_DIR / "processing_time_predictor.pkl")
reg_encoders = joblib.load(MODELS_DIR / "processing_time_encoders.pkl")

clf_model    = joblib.load(MODELS_DIR / "instrument_recommender.pkl")
clf_encoders = joblib.load(MODELS_DIR / "instrument_recommender_encoders.pkl")

with open(MODELS_DIR / "utilisation_config.json") as f:
    util_config = json.load(f)

print("All models loaded successfully.")

# ── Request schemas ────────────────────────────────────────────────────────────
class ProcessingTimeRequest(BaseModel):
    instrument_id:       str    # e.g. "INST_01"
    test_type:           str    # e.g. "WGS"
    sample_count:        int    # number of samples in the batch
    operator_shift:      str    # "morning", "afternoon", or "night"
    operator_experienced: int   # 1 = experienced, 0 = junior
    queue_depth:         int    # samples already waiting on this instrument
    utilisation_pct:     float  # current utilisation percentage

class InstrumentRequest(BaseModel):
    test_type:           str
    sample_count:        int
    operator_shift:      str
    operator_experienced: int
    queue_depth:         int
    utilisation_pct:     float

# ── Helper: safe label encoding ────────────────────────────────────────────────
def safe_encode(encoder, value, field_name):
    """Encode a categorical value. Raises a clean 400 error if value is unknown."""
    if value not in encoder.classes_:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid value '{value}' for field '{field_name}'. "
                   f"Valid options: {list(encoder.classes_)}"
        )
    return int(encoder.transform([value])[0])

# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": {
            "processing_time_predictor": True,
            "instrument_recommender":    True,
            "utilisation_analyser":      True,
        },
        "api_version": "1.0.0",
    }


@app.get("/valid-inputs")
def valid_inputs():
    """Returns all valid dropdown values. Used by the dashboard to populate inputs."""
    return {
        "instrument_ids":  list(INSTRUMENTS.keys()),
        "instrument_types": list({v["type"] for v in INSTRUMENTS.values()}),
        "test_types":      VALID_TEST_TYPES,
        "shifts":          VALID_SHIFTS,
        "operator_experienced": [0, 1],
    }


@app.post("/predict-processing-time")
def predict_processing_time(req: ProcessingTimeRequest):
    """
    Predicts how long a batch will take to process on the specified instrument.
    Returns predicted duration in hours.
    """
    # Validate instrument_id
    if req.instrument_id not in INSTRUMENTS:
        raise HTTPException(status_code=400,
                            detail=f"Unknown instrument_id: {req.instrument_id}")

    inst = INSTRUMENTS[req.instrument_id]

    # Encode categoricals using saved encoders
    inst_type_enc = safe_encode(reg_encoders["instrument_type"],
                                inst["type"], "instrument_type")
    test_type_enc = safe_encode(reg_encoders["test_type"],
                                req.test_type, "test_type")
    shift_enc     = safe_encode(reg_encoders["operator_shift"],
                                req.operator_shift, "operator_shift")

    # Build feature vector — must match training column order exactly
    features = np.array([[
        inst_type_enc,
        inst["age"],
        inst["capacity"],
        test_type_enc,
        req.sample_count,
        shift_enc,
        req.operator_experienced,
        req.queue_depth,
        req.utilisation_pct,
    ]])

    predicted_hrs = float(reg_model.predict(features)[0])
    predicted_hrs = max(round(predicted_hrs, 2), 0.5)  # floor at 30 minutes

    # TAT target lookup
    tat_targets = {
        "WGS": 72, "WES": 48, "RNA-Seq": 48,
        "Targeted-Panel": 24, "CNV-Analysis": 36, "Methylation": 60,
    }
    tat_target   = tat_targets.get(req.test_type, 48)
    queue_wait   = req.queue_depth * 0.5
    total_time   = predicted_hrs + queue_wait
    tat_at_risk  = total_time > (tat_target * 0.85)  # flag if within 15% of breach

    return {
        "instrument_id":        req.instrument_id,
        "instrument_type":      inst["type"],
        "test_type":            req.test_type,
        "predicted_duration_hrs": predicted_hrs,
        "queue_wait_hrs":       round(queue_wait, 2),
        "total_time_hrs":       round(total_time, 2),
        "tat_target_hrs":       tat_target,
        "tat_at_risk":          tat_at_risk,
    }


@app.post("/recommend-instrument")
def recommend_instrument(req: InstrumentRequest):
    """
    Recommends the most suitable instrument for an incoming batch.
    Returns top-3 recommendations with confidence scores.
    """
    test_type_enc = safe_encode(clf_encoders["test_type"],
                                req.test_type, "test_type")
    shift_enc     = safe_encode(clf_encoders["operator_shift"],
                                req.operator_shift, "operator_shift")

    features = np.array([[
        test_type_enc,
        req.sample_count,
        shift_enc,
        req.queue_depth,
        req.utilisation_pct,
        req.operator_experienced,
    ]])

    # Get probability scores for all instruments
    probabilities  = clf_model.predict_proba(features)[0]
    target_encoder = clf_encoders["instrument_id_target"]
    instrument_ids = target_encoder.classes_

    # Build ranked list
    ranked = sorted(
        zip(instrument_ids, probabilities),
        key=lambda x: x[1],
        reverse=True
    )

    top3 = []
    for inst_id, prob in ranked[:3]:
        inst = INSTRUMENTS[inst_id]
        top3.append({
            "instrument_id":       inst_id,
            "instrument_type":     inst["type"],
            "instrument_capacity": inst["capacity"],
            "confidence_pct":      round(float(prob) * 100, 1),
        })

    return {
        "test_type":        req.test_type,
        "sample_count":     req.sample_count,
        "recommendation":   top3[0],
        "alternatives":     top3[1:],
    }


@app.get("/utilisation-status")
def utilisation_status():
    """
    Returns current utilisation status for all instruments.
    Status is OVERLOADED (>=80%), OPTIMAL (40-79%), or UNDERUTILISED (<40%).
    """
    thresholds = util_config["thresholds"]
    stats      = util_config["instrument_stats"]

    summary = []
    overloaded_count    = 0
    underutilised_count = 0

    for s in stats:
        status = s["status"]
        if status == "OVERLOADED":
            overloaded_count += 1
        elif status == "UNDERUTILISED":
            underutilised_count += 1

        summary.append({
            "instrument_id":       s["instrument_id"],
            "instrument_type":     s["instrument_type"],
            "instrument_capacity": s["instrument_capacity"],
            "avg_utilisation_pct": s["avg_utilisation"],
            "max_utilisation_pct": s["max_utilisation"],
            "total_runs":          s["total_runs"],
            "status":              status,
        })

    return {
        "thresholds":           thresholds,
        "instruments":          summary,
        "overloaded_count":     overloaded_count,
        "underutilised_count":  underutilised_count,
        "optimal_count":        len(summary) - overloaded_count - underutilised_count,
    }
