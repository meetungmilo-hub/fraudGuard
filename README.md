# FraudGuard

PaySim experiments and a local FastAPI service for pre-execution transaction scoring. This portfolio demo does not execute transactions.

## Phase 5 · Local API

Install the requirements below and run Phase 4 to create the trusted local artifact `models/phase4_selection.joblib`. The API loads it once per worker at startup and fails to start if missing. No CSV or training step is needed while serving. From the repository root with the environment activated, run

```sh
python -m uvicorn src.api:app --host 127.0.0.1 --port 8015
```

Open [Swagger UI](http://127.0.0.1:8015/docs) or [health](http://127.0.0.1:8015/health). To stop the server press Ctrl+C in its terminal. [Notebook 05](notebooks/05_fraud_api.ipynb) teaches the same contract in Thai using an in-process TestClient.

Send a single JSON object to `POST /v1/predict` with Content-Type `application/json`.

```json
{"step":700,"type":"TRANSFER","amount":50000,"oldbalanceOrg":50000,"oldbalanceDest":0}
```

All keys are required. Use a positive integer step, TRANSFER or CASH_OUT, and finite nonnegative amounts. Only balances accept explicit null for training-median imputation. Invalid or extra fields return 422. The response includes score, threshold, alert (score >= threshold), model and version. HTTP 200 means inference succeeded regardless of alert. There is no authentication, persistence or transaction blocking. Keep the service on loopback.

The unit suite uses a temporary test artifact. One additional parity test runs when the real Phase 4 file exists.

## Reproduce

Use Python 3.14 in an isolated environment. Place the PaySim CSV at `data/raw/paysim.csv`. From the repository root run

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m jupyter lab
```

1. [Phase 1](notebooks/01_data_understanding.ipynb) explores the complete dataset.
2. [Phase 2](notebooks/02_feature_engineering.ipynb) reconstructs features and rules from cached Python bytecode and recorded counts. The original source and notebook were absent. Step cutoffs were recovered by matching cumulative counts.
3. [Phase 3](notebooks/03_model_training.ipynb) trains and compares candidates. Run all cells in order. Each run replaces the three local `models/*.joblib` candidates. Load only trusted local artifacts with `joblib.load(path)`. Pass a DataFrame containing step, type, amount, oldbalanceOrg and oldbalanceDest to the saved pipeline's `predict_proba` and use column 1 as a ranking score.
4. [Phase 4](notebooks/04_model_selection.ipynb) retrains independently from the CSV. Run once in order to reproduce the experiment. The final cell evaluates the previously frozen decision on the holdout.

Only TRANSFER and CASH_OUT qualify. Train uses steps 1–520 (2,653,729 rows, 5,781 frauds). Validation uses 521–631 (78,701 rows, 1,180 frauds). The CSV reader discards later rows during chunk selection. No test evaluation through Phase 3. Median balance imputation, scaling and encoding are fitted on train. Raw step only supplies hour of day. Zero balances retain separate indicators. Missing amount, type or step is invalid for inference.

## Phase 3 validation

Provisional score cutoff 0.5. Every method had 77,521 TN, zero FP, precision 1 and FPR 0. AP and ROC-AUC are omitted for binary rules.

| Method | TP | FN | Recall | F1 | AP | ROC-AUC | Amount recall | Median ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full balance | 1161 | 19 | .983898 | .991884 | — | — | .893139 | 13.77 |
| Full + transfer | 574 | 606 | .486441 | .654504 | — | — | .395301 | 12.29 |
| Full + receiver zero | 752 | 428 | .637288 | .778468 | — | — | .576209 | 10.73 |
| Logistic | 1172 | 8 | .993220 | .996599 | .996773 | .998451 | .972954 | 20.53 |
| Balanced logistic | 1179 | 1 | .999153 | .999576 | .999165 | .999153 | .999669 | 20.47 |
| XGBoost | 1177 | 3 | .997458 | .998727 | .999931 | .999999 | 1.000000 | 24.21 |

Windows headless run of Phase 3 cells took 36.19 s including CSV loading, fitting, validation, serialization and plots. Python peak working set was 990.23 MiB. Latency uses 30 warm calls on the first validation row including preprocessing. The rule path computes the three flags together. These timings exclude network and service overhead and vary by machine.

Balanced logistic missed one transaction worth 495,977.84. XGBoost missed three zero-amount frauds. Full balance accounts for about 97% of XGBoost gain importance, suggesting dependence on simulator patterns. Validation also drives early stopping. Phase 3 class-weighted scores are uncalibrated.

## Phase 4 selection and holdout

Train through step 520. Use 521–555 for XGBoost stopping, 556–593 for unweighted sigmoid calibration on raw margins and 594–631 for selection. Minimize the illustrative loss 10 FN + FP, breaking threshold ties toward the highest cutoff and model ties by log loss then name. Selection costs were 10 for logistic, 0 for balanced logistic and 6 for XGBoost. Balanced logistic also cost zero at 0.5. The selected 0.9997151269717814 cutoff lies on the edge of a perfect separation interval and can be sensitive to drift.

The local artifact `models/phase4_selection.joblib` contains the selected decision and metadata. Use `joblib.load(path)["decision"]` with trusted files only. Call `.score(rows)` or `.predict(rows)` on the five raw input columns. Keep the stored cutoff at full precision.

Test from step 632 had 37,979 rows. TP 1,246, FN 6, TN 36,727, FP 0. Recall 99.52%, precision 100%, F1 99.76%, amount recall 100% (six zero-value misses), cost 60. Brier 0.00004865 and log loss 0.00018877. The headless Windows run took 46.76 s, peak working set 994.85 MiB and median warm single inference 16.39 ms. This is an offline PaySim result. The holdout is now evaluated. Future tuning needs fresh data for an independent final estimate.
