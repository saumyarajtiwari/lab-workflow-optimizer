# Project 3 — Lab Workflow Optimizer

## What I built
An AI-driven instrument scheduling system for NGS laboratories. Three components:
- XGBoost regression model to predict processing time (MAE 0.90 hrs, R2 0.961)
- Random Forest classifier to recommend optimal instrument assignment (38% accuracy, 3x above random baseline)
- Rule-based utilisation analyser that flags instruments as OVERLOADED, OPTIMAL, or UNDERUTILISED

## What I learned

### Data generation
Synthetic data needs realistic patterns baked in — not just random numbers. I learned to think about what actually causes processing delays in a lab (instrument age, queue depth, shift patterns) and encode those as mathematical rules before training any model.

### Model performance expectations
38% accuracy on an 8-class classification problem sounds low until you calculate the random baseline (12.5%). The model is 3x better than random chance. I learned to always compare model performance against the baseline, not against 100%.

### API design
Keeping the INSTRUMENTS dictionary in both generate_data.py and train_model.py separately (instead of importing) avoids module path errors when running scripts from different directories. Self-contained files are easier to debug.

### Docker DNS fix
Docker push from WSL2 sometimes fails with retries due to DNS resolution issues. Fix: set Google DNS (8.8.8.8) in /etc/docker/daemon.json and restart Docker service.

## Model files
- models/processing_time_predictor.pkl — XGBoost regressor
- models/processing_time_encoders.pkl — LabelEncoders for categorical features
- models/instrument_recommender.pkl — Random Forest classifier
- models/instrument_recommender_encoders.pkl — LabelEncoders including target encoder
- models/utilisation_config.json — Rule-based thresholds and instrument stats

## Ports
- API: 8002
- Dashboard: 8503

## Links
- GitHub: https://github.com/saumyarajtiwari/lab-workflow-optimizer
- Docker Hub: https://hub.docker.com/r/saumyarajtiwari/lab-workflow-optimizer
