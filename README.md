# Lab Workflow Optimizer

A machine learning system for instrument scheduling and TAT intelligence in high-throughput genetic testing laboratories. Built for MGI-platform NGS workflows where instrument utilisation, queue depth, and operator shift patterns directly affect turnaround time compliance.

---

## The Problem

In a clinical genomics laboratory running 500–1,000 samples per week, scheduling decisions are often made manually. A lab coordinator assigns incoming batches to instruments based on experience and availability — without a systematic view of queue depth, utilisation trends, or downstream TAT risk. This works at low volume. At scale, it creates bottlenecks: overloaded instruments breach TAT targets, underutilised instruments sit idle, and the root cause is only visible after the fact.

The three questions this system answers at scheduling time:

1. How long will this batch take to process on this instrument, given current queue depth and operator shift?
2. Which instrument should this batch be assigned to?
3. Which instruments are at risk of overload right now?

---

## System Components

**Processing Time Predictor**
XGBoost regression model. Given instrument type, test type, sample count, operator shift, and queue depth — predicts processing duration in hours. Trained on 1,000 synthetic scheduling records generated from first-principles NGS workflow rules.

**Instrument Recommender**
Random Forest classification model. Given an incoming batch specification, recommends the optimal instrument from the available fleet. Returns top-3 ranked recommendations with confidence scores.

**Utilisation Analyser**
Rule-based engine. Classifies each instrument as OVERLOADED (≥80% utilisation), OPTIMAL (40–79%), or UNDERUTILISED (<40%) based on historical scheduling data. Configuration is stored as a JSON file so thresholds can be adjusted without retraining.

**FastAPI Backend**
Serves all three models via REST endpoints. Runs on port 8002.

**Streamlit Dashboard**
Clinical-style interface for lab coordinators. Shows processing time prediction, instrument recommendation with confidence, TAT risk status, and a full fleet utilisation chart. Runs on port 8503.

---

## Model Performance

**Processing Time Predictor — XGBoost Regressor**

| Metric | Value |
|--------|-------|
| MAE    | 0.90 hrs |
| RMSE   | 1.17 hrs |
| R2     | 0.961 |

The model explains 96.1% of variance in processing time. Mean absolute error of 0.90 hours is within acceptable tolerance for scheduling decisions where TAT targets are measured in 24–72 hour windows.

**Instrument Recommender — Random Forest Classifier**

| Metric | Value |
|--------|-------|
| Accuracy | 38.0% |
| Baseline (random) | 12.5% |
| Signal ratio | 3.0x above chance |

Instrument assignment in a real lab contains genuine randomness — operators make context-dependent decisions not fully captured in structured features. 38% accuracy against an 8-class problem (12.5% random baseline) represents a meaningful signal. DNBSEQ-T7 instruments (INST_03, INST_04) show the strongest classification performance, consistent with their use as the primary high-capacity platform for large WGS batches.

---

## Instruments Simulated

| ID | Type | Capacity |
|----|------|----------|
| INST_01 | DNBSEQ-G400 | 96 samples |
| INST_02 | DNBSEQ-G400 | 96 samples |
| INST_03 | DNBSEQ-T7 | 192 samples |
| INST_04 | DNBSEQ-T7 | 192 samples |
| INST_05 | MGISEQ-2000 | 64 samples |
| INST_06 | MGISEQ-2000 | 64 samples |
| INST_07 | DNBSEQ-E25 | 48 samples |
| INST_08 | DNBSEQ-E25 | 48 samples |

---

## Project Structure
```
lab-workflow-optimizer/
├── data/
│   ├── synthetic/          # Generated training data (lab_schedules.csv)
│   └── real/               # Drop real lab export here to retrain
├── models/                 # Trained model files (.pkl) and utilisation config (.json)
├── src/
│   ├── generate_data.py    # Synthetic dataset generation
│   └── train_model.py      # Model training pipeline
├── api/
│   └── app.py              # FastAPI backend (port 8002)
├── dashboard/
│   └── app.py              # Streamlit clinical dashboard (port 8503)
├── notes/                  # Learning notes written during build
├── .streamlit/
│   └── config.toml         # Streamlit theme configuration
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Quickstart

**Clone and run locally:**
```bash
git clone https://github.com/saumyarajtiwari/lab-workflow-optimizer
cd lab-workflow-optimizer
pip install -r requirements.txt
python3 src/generate_data.py
python3 src/train_model.py
uvicorn api.app:app --port 8002 &
streamlit run dashboard/app.py --server.port 8503
```

**Run with Docker:**
```bash
docker pull saumyarajtiwari/lab-workflow-optimizer
docker-compose up
```

**API endpoints:**
```
GET  /health                     Health check
GET  /valid-inputs               Valid dropdown values
POST /predict-processing-time    Predict batch processing duration
POST /recommend-instrument       Get instrument recommendation
GET  /utilisation-status         Fleet utilisation overview
```

---

## Data Design

Training data is synthetic, generated by `src/generate_data.py` using first-principles rules derived from NGS laboratory workflows:

- Instrument age (1–3 scale) adds processing overhead proportional to age category
- Night shift adds 1.2 hours overhead; afternoon shift adds 0.5 hours
- Sample volume scales processing time relative to instrument capacity
- Queue depth introduces proportional delay through a multiplicative factor
- TAT targets are set per test type: WGS 72 hrs, WES 48 hrs, Targeted Panel 24 hrs

To use real data: export your LIMS scheduling records to CSV, map columns to the schema in `data/synthetic/lab_schedules.csv`, place the file in `data/real/`, and rerun `src/train_model.py` pointing to the new path.

---

## Part of the AI Laboratory Intelligence Platform

This project is the third of three tools built as a unified AI platform for genetic testing laboratories:

| Project | Function | Repository |
|---------|----------|------------|
| NGS Run Failure Predictor | Predicts sequencing run failure before it occurs | [github.com/saumyarajtiwari/ngs-run-failure-predictor](https://github.com/saumyarajtiwari/ngs-run-failure-predictor) |
| Sample Tracking System | TAT prediction and anomaly detection across workflow stages | [github.com/saumyarajtiwari/sample-tracking-system](https://github.com/saumyarajtiwari/sample-tracking-system) |
| Lab Workflow Optimizer | Instrument scheduling and utilisation intelligence | [github.com/saumyarajtiwari/lab-workflow-optimizer](https://github.com/saumyarajtiwari/lab-workflow-optimizer) |

---

## Author

**Saumyaraj Tiwari**
Genetics and Genomics Laboratory Professional — NGS sequencing, MGI platform

- GitHub: [github.com/saumyarajtiwari](https://github.com/saumyarajtiwari)
- LinkedIn: [linkedin.com/in/saumyarajtiwari](https://linkedin.com/in/saumyarajtiwari)
