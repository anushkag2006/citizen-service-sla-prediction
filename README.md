# Citizen Service Predictive Analytics Model (Delhi E-Governance, SLA-breach prediction)

Predicts, at the moment a citizen-service request is submitted, whether it will breach its SLA, so the department can act early (add staff, chase documents) instead of reacting after the damage is done.

> **Data note.** The brief describes a *fictional* Delhi citizen-services mission and ships no data file. `generate_data.py` therefore simulates ~800,000 requests (Jan 2025 - Jun 2026) with the quirks the brief lists: one citizen under several mobile numbers, office codes renamed mid-year, free-text status/remarks fields, missing values, and outcome columns that leak the answer. All results describe this simulated data, not real Delhi operations.

## Repository layout
| Path | What it is |
|---|---|
| `Citizen_Service_SLA_Model.ipynb` | Full analysis, executed (EDA, leakage check, time-aware split, features, models, SHAP/PDP, actions, fairness, success check) |
| `generate_data.py` | Seeded simulator that creates `data/citizen_service_requests.csv` and the ground-truth files in `generator_truth/` |
| `outputs/sla_breach_model.joblib` | Trained model bundle (model, feature list, train-only encoders, imputers, threshold, calibrator) |
| `outputs/metrics.json`, `outputs/*.png` | Metrics and figures used in the report and deck |
| `MODEL_CARD.md` | Intended use, data, performance, limitations |
| `deliverables/` | Word report, 8-slide deck and the project description text |
| `data/sample_2000_rows.csv` | First 2,000 rows for a quick look (full 800k-row file is recreated by `generate_data.py`; it is too big for GitHub) |
| `build/` | `nb_source.py` (notebook source) and `build_deliverables.py` (rebuilds the report, deck, README, model card and description from the executed notebook) |

## Run it
```bash
pip install -r requirements.txt
python generate_data.py                      # writes data/citizen_service_requests.csv (seed 42)
jupyter nbconvert --to notebook --execute --inplace Citizen_Service_SLA_Model.ipynb   # ~10 min on 2 CPUs
```
Run commands from the repository root (paths are relative; set `PROJECT_ROOT` to override).

## Headline results (test period 2026-03-01 to 2026-05-15, 103,479 requests)
| Model | Recall @ precision >= 50% | PR-AUC | ROC-AUC |
|---|---|---|---|
| Baseline (service breach rate) | 0.006 | 0.331 | 0.624 |
| Logistic regression | 0.341 | 0.465 | 0.718 |
| Random forest | 0.319 | 0.455 | 0.711 |
| **Gradient boosting (tuned)** | **0.354** | **0.468** | **0.720** |

* Gradient boosting beats the naive baseline by +41% PR-AUC and +15.4% ROC-AUC. Against logistic regression the gain is small (+3.6% recall, +0.7% PR-AUC), so the 15% target is met against the naive baseline but not against logistic regression, and a simple model is nearly as good.
* Test vs validation recall gap: 1.4% (limit 5%).
* Citizen linking: 423,039 mobile numbers become 394,232 citizens (truth 389,221); 85% of multi-number people fully merged, 34 wrong merges.
* Top drivers: office history, service complexity, channel, documents uploaded, requests per staff member.
* At the chosen threshold the model flags 16.2% of requests with 51% precision and 34% recall; under assumed costs (missed breach = 5, false alarm = 1) that cuts expected cost by 28% versus doing nothing.
* Known weakness: the South West district drifts upward from March 2026 and the model under-predicts it by 7.4 points; a district-level calibration offset roughly halves the gap.
