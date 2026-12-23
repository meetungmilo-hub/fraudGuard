# FraudGuard

PaySim experiments and a local FastAPI service for pre-execution transaction scoring. This portfolio demo does not execute transactions.

## Phase 7 · Docker Compose

Use Docker Desktop in Linux container mode, Python on the host and the trusted Phase 4 LR artifact at `models/phase4_selection.joblib`. A fresh clone needs Phase 4 first. The image does not include the artifact, training data or XGBoost. Run the following from the project root in PowerShell. The tar build works with OneDrive directories where BuildKit can fail with "invalid file request".

```powershell
$file = "$env:LOCALAPPDATA\FraudGuard\compose.env"
.\.venv\Scripts\python.exe scripts/compose_env.py $file
.\.venv\Scripts\python.exe scripts/build_api.py
docker compose --env-file $file config --quiet
docker compose --env-file $file up -d --no-build --wait
docker compose --env-file $file ps
```

On a normal filesystem you can use `docker compose --env-file $file up -d --build --wait` instead of the tar build and no-build startup. Keep the same private credentials file for the lifetime of the volume. The generator never overwrites it. These are local demo credentials exposed to Docker administrators via the environment. Do not share full Compose config, inspect output or the env file.

Open [Phase 7 docs](http://127.0.0.1:8017/docs), [health](http://127.0.0.1:8017/health) and [history](http://127.0.0.1:8017/v1/predictions). [Notebook 07](notebooks/07_docker_compose.ipynb) runs on the Windows host and adds one synthetic row. Only the API is published on loopback. The API connects to db:5432 over the project network. PostgreSQL 18 stores data in the separate fraudguard-phase7_pgdata volume. Initialization SQL runs only on an empty data directory. Existing databases need explicit migrations for future schema or role changes.

### Verify persistence and run the live test

Keep the same PowerShell session or redefine $file. Start with at least one saved prediction. Recreating the two containers causes brief downtime. It keeps the volume.

```powershell
$base = 'http://127.0.0.1:8017/v1/predictions'
$row = (Invoke-RestMethod "${base}?limit=1")[0]
docker compose --env-file $file up -d --no-build --force-recreate --wait
Invoke-RestMethod "$base/$($row.id)"
$env:FRAUDGUARD_COMPOSE_TEST = '1'
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_compose.py -v
```

The opt-in test adds two synthetic rows. Phase 6 integration tests still use a separate test database. For troubleshooting use `docker compose --env-file $file logs --tail 50 api db`. Stop with `docker compose --env-file $file down` to keep the volume. Do not add -v if you need the history. The Phase 6 native cluster on port 55436 is independent.

## Phase 6 · PostgreSQL prediction history

Use the Phase 4 artifact, Python dependencies below and PostgreSQL 18 command-line tools on PATH. The Windows helper creates a dedicated cluster in `%LOCALAPPDATA%\FraudGuard` on 127.0.0.1:55436, outside the repository. It creates local credentials in plaintext files there. Keep that folder private. Do not copy it into Git. Run from the project root in PowerShell.

```powershell
.\.venv\Scripts\python.exe scripts/local_db.py start
$env:FRAUDGUARD_DATABASE_URL = (Get-Content "$env:LOCALAPPDATA\FraudGuard\database-url.txt" -Raw).Trim()
$env:FRAUDGUARD_TEST_URL = $env:FRAUDGUARD_DATABASE_URL + '_test'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8016
```

Open [Phase 6 docs](http://127.0.0.1:8016/docs) and check that [health](http://127.0.0.1:8016/health) reports history enabled. [Notebook 06](notebooks/06_prediction_history.ipynb) sends three synthetic requests on each run, checks SQL parity and explains transactions, aggregation, pagination and indexes in Thai. Stop your Uvicorn terminal with Ctrl+C and stop the demo cluster with `.\.venv\Scripts\python.exe scripts/local_db.py stop`. Data survives restarts.

| Route | Behavior |
|---|---|
| POST /v1/predict | With storage enabled, commits one row and returns prediction_id alongside the Phase 5 fields. Repeated submissions create new IDs. |
| GET /v1/predictions/{prediction_id} | Reads one result or returns 404. |
| GET /v1/predictions?limit=20&alert=true&before_id=100 | Descending ID order. All filters optional. Limit 1–100. Use the last ID as the next exclusive cursor. |

On other platforms apply [the schema](sql/001_predictions.sql) to a dedicated PostgreSQL database as its owner. Grant the application role SELECT and INSERT on predictions and set FRAUDGUARD_DATABASE_URL before importing src.api. Use a separate test database with permission to create schemas for FRAUDGUARD_TEST_URL. Integration tests use temporary unique schemas and skip without this variable. No balances, account identifiers or true fraud labels are stored. Alert rates cannot measure recall or precision. Each operation uses a short connection. Use synthetic data on loopback only.

Without FRAUDGUARD_DATABASE_URL, Phase 5 behavior remains available and history routes return 503. If configured storage fails, database errors return 503 rather than a successful prediction. The application does not silently switch modes.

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
