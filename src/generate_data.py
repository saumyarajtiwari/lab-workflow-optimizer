"""
generate_data.py
----------------
Generates 1,000 synthetic lab scheduling records for the Lab Workflow Optimizer.

Each record represents one batch of samples processed on a single instrument.
Realistic patterns are baked in:
  - Instrument age and type affect processing speed
  - Night shift adds processing overhead
  - High queue depth causes TAT breaches
  - Utilisation above 80% flags the instrument as overloaded

Output: data/synthetic/lab_schedules.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ── Reproducibility ────────────────────────────────────────────────────────────
np.random.seed(42)
N = 1000  # number of records to generate

# ── Instrument definitions ─────────────────────────────────────────────────────
# Each instrument has: type, capacity (samples per run), age category (1=new, 3=old)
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

INSTRUMENT_IDS  = list(INSTRUMENTS.keys())
TEST_TYPES      = ["WGS", "WES", "RNA-Seq", "Targeted-Panel", "CNV-Analysis", "Methylation"]
OPERATOR_IDS    = [f"OPR_{str(i).zfill(2)}" for i in range(1, 11)]  # OPR_01 to OPR_10
SHIFTS          = ["morning", "afternoon", "night"]
DELAY_REASONS   = ["instrument_error", "reagent_shortage", "operator_unavailable",
                   "sample_quality", "queue_overflow", "none"]

# ── Base processing times per test type (hours) ────────────────────────────────
# Reflects real NGS workflow complexity
BASE_PROCESSING_TIME = {
    "WGS":             18.0,
    "WES":             12.0,
    "RNA-Seq":         10.0,
    "Targeted-Panel":   6.0,
    "CNV-Analysis":     8.0,
    "Methylation":     14.0,
}

# ── TAT targets per test type (hours) ─────────────────────────────────────────
TAT_TARGET = {
    "WGS":             72,
    "WES":             48,
    "RNA-Seq":         48,
    "Targeted-Panel":  24,
    "CNV-Analysis":    36,
    "Methylation":     60,
}

# ── Helper: calculate processing duration with realistic noise ─────────────────
def compute_processing_time(test_type, instrument_id, shift, sample_count, queue_depth):
    """
    Builds processing time from first principles:
      base time + instrument age penalty + shift overhead + sample volume scaling + queue pressure
    Returns hours as a float.
    """
    base          = BASE_PROCESSING_TIME[test_type]
    age_penalty   = (INSTRUMENTS[instrument_id]["age"] - 1) * 1.5   # 0, 1.5, or 3.0 hrs
    shift_penalty = 1.2 if shift == "night" else (0.5 if shift == "afternoon" else 0.0)
    capacity      = INSTRUMENTS[instrument_id]["capacity"]
    volume_factor = 1 + (sample_count / capacity) * 0.3             # more samples = longer
    queue_factor  = 1 + (queue_depth / 20) * 0.4                    # deeper queue = slower start
    noise         = np.random.normal(0, 0.8)                        # natural variance

    duration = (base + age_penalty + shift_penalty) * volume_factor * queue_factor + noise
    return max(round(duration, 2), 1.0)  # minimum 1 hour

# ── Generate records ───────────────────────────────────────────────────────────
records = []

for i in range(N):
    instrument_id   = np.random.choice(INSTRUMENT_IDS)
    instrument_info = INSTRUMENTS[instrument_id]
    test_type       = np.random.choice(TEST_TYPES)
    operator_id     = np.random.choice(OPERATOR_IDS)
    shift           = np.random.choice(SHIFTS, p=[0.45, 0.35, 0.20])  # night shift is rarer
    capacity        = instrument_info["capacity"]

    # Sample count: 10% to 100% of instrument capacity
    sample_count    = int(np.random.uniform(0.1, 1.0) * capacity)
    sample_count    = max(sample_count, 1)

    # Queue depth: 0 to 25 samples already waiting
    queue_depth     = int(np.random.exponential(scale=6))
    queue_depth     = min(queue_depth, 25)

    # Utilisation: what fraction of capacity is currently committed
    utilisation_pct = round(min((sample_count + queue_depth) / capacity * 100, 100), 1)

    # Overloaded flag: rule-based, above 80% utilisation
    overloaded      = int(utilisation_pct >= 80)

    # Processing time
    actual_duration = compute_processing_time(test_type, instrument_id, shift, sample_count, queue_depth)

    # Predicted duration: add small prediction error (simulates model output)
    predicted_duration = round(actual_duration * np.random.uniform(0.88, 1.12), 2)

    # TAT outcome: breached if actual_duration + queue wait > TAT target
    queue_wait      = queue_depth * 0.5  # each queued sample adds ~30 min wait
    total_time      = actual_duration + queue_wait
    tat_target      = TAT_TARGET[test_type]
    tat_breached    = int(total_time > tat_target)

    # Delay reason: only assigned if breached
    if tat_breached:
        if overloaded:
            delay_reason = np.random.choice(["queue_overflow", "instrument_error"], p=[0.7, 0.3])
        elif shift == "night":
            delay_reason = np.random.choice(["operator_unavailable", "reagent_shortage"], p=[0.6, 0.4])
        else:
            delay_reason = np.random.choice(DELAY_REASONS[:-1])  # exclude "none"
    else:
        delay_reason = "none"

    # Operator experience: senior operators (OPR_01 to OPR_05) cause fewer delays
    operator_num    = int(operator_id.split("_")[1])
    experience_flag = 1 if operator_num <= 5 else 0  # 1 = experienced

    records.append({
        "record_id":           f"REC_{str(i+1).zfill(4)}",
        "instrument_id":       instrument_id,
        "instrument_type":     instrument_info["type"],
        "instrument_capacity": capacity,
        "instrument_age":      instrument_info["age"],
        "test_type":           test_type,
        "sample_count":        sample_count,
        "operator_id":         operator_id,
        "operator_shift":      shift,
        "operator_experienced":experience_flag,
        "queue_depth":         queue_depth,
        "utilisation_pct":     utilisation_pct,
        "overloaded":          overloaded,
        "actual_duration_hrs": actual_duration,
        "predicted_duration_hrs": predicted_duration,
        "tat_target_hrs":      tat_target,
        "total_time_hrs":      round(total_time, 2),
        "tat_breached":        tat_breached,
        "delay_reason":        delay_reason,
    })

# ── Save to CSV ────────────────────────────────────────────────────────────────
output_path = Path("data/synthetic/lab_schedules.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

df = pd.DataFrame(records)
df.to_csv(output_path, index=False)

# ── Summary report ─────────────────────────────────────────────────────────────
print("Dataset generated successfully.")
print(f"  Records:          {len(df)}")
print(f"  Columns:          {len(df.columns)}")
print(f"  TAT breach rate:  {df['tat_breached'].mean()*100:.1f}%")
print(f"  Overloaded rate:  {df['overloaded'].mean()*100:.1f}%")
print(f"  Avg duration:     {df['actual_duration_hrs'].mean():.2f} hrs")
print(f"  Saved to:         {output_path}")
