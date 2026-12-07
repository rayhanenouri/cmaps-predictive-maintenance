# TurboPHM: turbofan engine remaining useful life

**Predicts how many cycles each engine has left before failure from 21 sensors (NASA C-MAPSS FD001), and flags engines with abnormal sensor patterns.**

![CI](https://github.com/rayhanenouri/cmaps-predictive-maintenance/actions/workflows/ci.yml/badge.svg)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

**[Fleet report](https://rayhanenouri.github.io/cmaps-predictive-maintenance/)**: metrics, baselines and all 100 test engines ranked by urgency, rebuilt from the code on every merge · [Interactive dashboard](https://cmaps-predictive-maintenance.onrender.com/) (free host, can take about a minute to wake up)

## Motivation

During my aviation maintenance internship at Tunisair Technics, I worked alongside senior engineers on Airbus A320 and A330 systems. In the engine workshop, I observed CFM56 turbofan engines ; the same engine family modeled in this dataset, during overhaul procedures. What struck me was how much maintenance scheduling still relied on fixed intervals rather than actual engine condition. This project is my attempt to understand and implement the data-driven alternative: predicting when an engine actually needs attention, not when the calendar says so.

## Results

Evaluated on the 100 held-out test engines (last recorded cycle of each) against NASA's ground-truth RUL.

| Model | RMSE (cycles) | R² |
|---|---|---|
| Mean predictor (naive) | 41.94 | -0.10 |
| Linear regression, same 55 features | 20.50 | 0.74 |
| **XGBoost** | **18.90** | **0.78** |

55% of XGBoost predictions are within ±10 cycles and 77% within ±20. Linear regression on the same features is close: most of the signal comes from the feature engineering, and XGBoost adds 7.8% lower RMSE.

![Predicted vs actual RUL](docs/predicted_vs_actual.png)

### Anomaly detection (Isolation Forest)

Unsupervised (contamination 10%, 100 trees), trained without RUL labels. An engine is flagged when its last cycle is anomalous, and evaluated against engines that truly fail soon:

| "Failing soon" means | Engines | Flagged | Correct | Precision | Recall |
|---|---|---|---|---|---|
| RUL < 20 cycles | 13 | 11 | 8 | 73% | 62% |
| RUL < 30 cycles | 25 | 11 | 11 | 100% | 44% |

## Method

1. **Data:** FD001, 100 run-to-failure training engines (20,631 cycles), one operating condition, one fault mode (HPC degradation). Each row has 3 operating settings and 21 sensors.
2. **Labels:** RUL = last cycle − current cycle, capped at 125 cycles (piece-wise RUL, standard in the prognostics literature: early in life there is no degradation signal to learn from).
3. **Features:** the 13 columns with near-zero variance (3 operating settings, 10 sensors) are dropped, leaving 11 sensors. Per engine, rolling mean and standard deviation over 5 and 10 cycles are added: 55 features. MinMaxScaler is fitted on the training set only.
4. **Model:** XGBoost regressor, 300 trees, depth 6, learning rate 0.05, subsample 0.8. Hyperparameters were set once and not tuned on the test set.
5. **Monitoring:** Streamlit dashboard with per-engine status (critical under 20 predicted cycles, monitor 20 to 50, healthy above), sensor trends and degradation trajectory.

![Degradation curves](docs/degradation_curves.png)

## Reproduce

```bash
git clone https://github.com/rayhanenouri/cmaps-predictive-maintenance.git && cd cmaps-predictive-maintenance
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python -m src.model                  # train, prints RMSE and R²
python -m src.evaluate               # error bands and plots in results/
python -m src.baseline               # mean predictor and linear regression baselines
python -m src.anomaly_detection      # Isolation Forest at both thresholds
python -m report.build_report        # the static fleet report in _site/
streamlit run app.py                 # dashboard
pytest                               # data tests, plus retraining checks of the numbers above
```

The NASA data files are included in `data/` (public domain), so every number can be reproduced from a clone. CI retrains the model and fails if the reported RMSE, R² or error bands change.

## Limitations

- FD001 only: one operating condition and one fault mode. FD002 to FD004 (six conditions, two fault modes) are harder and not covered.
- Simulated data and 100 test engines: another subset or split would move the numbers.
- Published deep-learning models (CNN, LSTM) report lower RMSE on FD001; this project is a feature-engineering + gradient-boosting approach.
- Anomaly detection rests on few positive engines (13 at the 20-cycle threshold), so precision and recall shift a lot with the threshold.

## Industry context

Airlines and MRO providers run condition-based maintenance on fleet telemetry. This project reproduces the core of that approach on public data: sensor-based degradation modelling and RUL forecasting from run-to-failure trajectories.

## Project Management

I planned the work with GitHub milestones, then moved the backlog to Jira (6 epics, 49 stories) and documented each phase in Confluence.

![Jira epics](docs/jira_epics.png)

![Confluence documentation](docs/confluence_workflow.png)

## Repository structure

```
src/
  data_loader.py           load FD001, compute capped RUL labels
  feature_engineering.py   variance filter, rolling features, scaling
  model.py                 XGBoost training
  evaluate.py              metrics and plots
  baseline.py              mean predictor and linear regression baselines
  anomaly_detection.py     Isolation Forest
report/build_report.py     static fleet report (GitHub Pages)
app.py                     Streamlit dashboard
tests/                     pytest suite (runs in CI)
notebooks/                 exploration notebook
data/                      NASA C-MAPSS FD001 files
models/                    trained artifacts used by the dashboard
docs/                      figures for this README
```

## Dataset

A. Saxena and K. Goebel, "Turbofan Engine Degradation Simulation Data Set", NASA Prognostics Data Repository, NASA Ames Research Center.

## Author

**Rayhane Nouri**, engineering student, ENSIT Tunisia · [GitHub](https://github.com/rayhanenouri) · [LinkedIn](https://www.linkedin.com/in/rayhane-nouri-engineer/)
