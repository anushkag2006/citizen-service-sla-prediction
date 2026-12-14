# Model card: SLA-breach predictor for citizen service requests

## Summary
Gradient-boosted classifier (LightGBM) that estimates the probability that a service request will close after its SLA deadline, using only information known when the request is submitted.

## Intended use
Rank newly submitted requests so supervisors can pre-empt likely breaches (chase missing documents, rebalance staff). It is a prioritisation aid for human reviewers. It must **not** be used to deny, delay or de-prioritise any citizen's service, and it makes no judgement about individuals.

## Data
* Simulated Delhi e-governance log, 800,000 rows, 2025-01-01 to 2026-06-30 (see `generate_data.py`). 780,361 rows have a known outcome; breach rate 24.9%.
* Not real citizen data. Quirks reproduced from the brief: multiple mobile numbers per citizen, mid-year office re-coding (159 codes map to 120 offices), free-text remarks, missing values.
* Citizens are linked across mobile numbers through name + date of birth + masked ID: 423,039 numbers become 394,232 citizens (truth 389,221); 85% of multi-number people are fully merged and 34 linked IDs wrongly mix people.
* Leakage removed: `closed_at`, `turnaround_days` and `final_status_text` (AUC 0.99 on their own) are dropped. Outcome-based features (office/district breach history) use only requests submitted at least 45 days earlier, the longest SLA.

## Training and evaluation
* Time-aware split with embargo gaps: train 2025-01-01..2025-11-15 (474,948), validation 2026-01-01..2026-02-15 (60,792), test 2026-03-01..2026-05-15 (103,479).
* 36 features: office workload and staffing ratios, rolling arrival counts, citizen history, lagged breach rates, train-only target encodings, calendar fields, normalised intake remarks.
* Models: naive baseline, logistic regression, random forest, LightGBM (tuned by randomised search with time-series cross-validation).
* Agreed metric: **recall at precision >= 50%**, because staff can review only a limited number of flags and each flag must be right about half the time.

## Performance (test)
Recall@P50 0.354, PR-AUC 0.468, ROC-AUC 0.720. Validation-to-test gap 1.4% (recall) and 0.9% (PR-AUC). Calibration error (ECE) 0.007.
Operating point: threshold 0.371 flags 16.2% of requests, precision 50.6%, recall 34.3%.

## Explanations
SHAP and partial dependence show risk rising with office breach history, service complexity, requests per staff member and incomplete documents, and falling with more uploaded documents. These match operational common sense.

## Limitations and risks
* **Synthetic data.** Performance on real Delhi data is unknown; retrain and re-validate before any use.
* **Modest signal.** ROC-AUC is about 0.72 and about two thirds of breaches are not flagged at the chosen threshold. Logistic regression is almost as accurate (gradient boosting is only +3.6% recall, +0.7% PR-AUC better), so a simpler model may be preferable in production. The 15% improvement target is met against the naive baseline, not against logistic regression.
* **Citizen identity.** Linking depends on the ID field; about 15% of people with several numbers stay split because their ID was blank. With real data, use a stable ID token.
* **Drift.** The South West district deteriorates from March 2026 and the model under-predicts it by 7.4 percentage points (after a district offset: 3.7). Monitor calibration by district monthly and retrain regularly.
* **Cost assumptions.** The 5:1 cost ratio for missed breaches versus false alarms is an assumption to confirm with the department.
* **Fairness.** Error rates differ by district (recall ranges from 12% in New Delhi to 53% in South), mostly reflecting different base rates and the South West drift. Check subgroup performance before deployment.
* Associations, not causes: the staffing what-if (+3 staff in the 10 busiest offices, -15.3% expected breaches) should be validated with a pilot.
