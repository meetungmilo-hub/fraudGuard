"""Local, single-transaction inference for the frozen Phase 4 PaySim decision."""
from contextlib import asynccontextmanager, ExitStack
from datetime import datetime
from math import isfinite
import os
from pathlib import Path
from typing import Annotated, Literal

import joblib
import pandas as pd
import psycopg
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi import Path as PathParam
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from redis import Redis, RedisError
from redis.backoff import NoBackoff
from redis.retry import Retry

from src.features import INPUTS
from src.history import History

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "phase4_selection.joblib"
Money = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Transaction(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    step: int = Field(ge=1, le=2**63 - 1)
    type: Literal["TRANSFER", "CASH_OUT"]
    amount: Money
    oldbalanceOrg: Money | None
    oldbalanceDest: Money | None


class DecisionFields(BaseModel):
    score: float = Field(ge=0, le=1)
    threshold: float
    alert: bool
    model: str
    version: str


class Prediction(DecisionFields):
    prediction_id: int | None = None


class Record(DecisionFields):
    id: int
    created_at: datetime
    step: int
    transaction_type: str
    amount: float


def cached_record(history, cache, prediction_id):
    """Cache only committed, append-only history. Never cache misses or POSTs."""
    if cache is None:
        return history.get(prediction_id), "BYPASS"
    key = f"fraudguard:v1:prediction:{prediction_id}"
    try:
        value = cache.get(key)
        if value is not None:
            record = Record.model_validate_json(value)
            if record.id == prediction_id:
                return record, "HIT"
    except RedisError:
        return history.get(prediction_id), "BYPASS"
    except ValidationError:
        pass  # Replace malformed entries with the authoritative row.

    row = history.get(prediction_id)
    if row is not None:
        try:
            cache.set(key, Record.model_validate(row).model_dump_json(), ex=60)
        except RedisError:
            return row, "BYPASS"
    return row, "MISS"


def create_app(path: Path = MODEL_PATH, *, database_url: str | None = None,
               pool_size: int = 0, redis_url: str | None = None) -> FastAPI:
    if not 0 <= pool_size <= 32:
        raise ValueError("Pool size must be in 0..32")
    history = History(database_url) if database_url else None
    cache = None

    def require_history():
        if history is None:
            raise HTTPException(503, "Prediction history is disabled")
        return history

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal cache
        if not path.is_file():
            raise RuntimeError("Missing Phase 4 artifact. Run notebooks/04_model_selection.ipynb.")
        artifact = joblib.load(path)
        decision = artifact["decision"]
        if (tuple(artifact["inputs"]) != INPUTS or artifact["version"] != "phase4-v1"
                or not callable(getattr(decision, "score", None))
                or not 0 <= decision.threshold <= 1):
            raise RuntimeError("Incompatible Phase 4 artifact")
        app.state.decision = decision
        app.state.version = artifact["version"]
        with ExitStack() as stack:
            if history and pool_size:
                stack.enter_context(history.pooled(pool_size))
            if history and redis_url:
                cache = Redis.from_url(redis_url, socket_connect_timeout=.15, socket_timeout=.15,
                                       retry=Retry(NoBackoff(), 0))
                stack.callback(cache.close)
            yield

    app = FastAPI(title="FraudGuard", version="1.2.0", lifespan=lifespan,
                  description="Offline PaySim model served locally. Alerts are simulation results.")

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        # Avoid echoing raw values, including non-JSON floats, in error responses.
        return JSONResponse(status_code=422, content={"detail": [
            {"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()
        ]})

    @app.exception_handler(psycopg.Error)
    async def database_error(request: Request, exc: psycopg.Error):
        return JSONResponse(status_code=503, content={"detail": "Prediction storage unavailable"})

    @app.get("/health")
    def health():
        if history:
            history.check()
        return {"status": "ready", "model": app.state.decision.name, "version": app.state.version,
                "history": "enabled" if history else "disabled"}

    @app.get("/v1/predictions", response_model=list[Record])
    def predictions(limit: Annotated[int, Query(ge=1, le=100)] = 20,
                    before_id: Annotated[int | None, Query(ge=1, le=2**63-1)] = None,
                    alert: bool | None = None):
        return require_history().page(limit, before_id, alert)

    @app.get("/v1/predictions/{prediction_id}", response_model=Record)
    def prediction_by_id(prediction_id: Annotated[int, PathParam(ge=1, le=2**63-1)],
                         response: Response):
        record, status = cached_record(require_history(), cache, prediction_id)
        response.headers["X-Cache"] = status
        if record is None:
            raise HTTPException(404, "Prediction not found")
        return record

    @app.post("/v1/predict", response_model=Prediction, response_model_exclude_none=True)
    def predict(transaction: Transaction):
        decision = app.state.decision
        row = pd.DataFrame([transaction.model_dump()], columns=INPUTS)
        try:
            score = float(decision.score(row)[0])
        except (ValueError, OverflowError) as exc:
            raise HTTPException(422, "Cannot compute finite transaction features") from exc
        if not isfinite(score) or not 0 <= score <= 1:
            raise HTTPException(500, "Invalid model score")
        result = Prediction(score=score, threshold=decision.threshold,
                          alert=score >= decision.threshold, model=decision.name,
                          version=app.state.version)
        if history:
            result.prediction_id = history.add(transaction, result)
        return result

    return app


app = create_app(database_url=os.getenv("FRAUDGUARD_DATABASE_URL"),
                 pool_size=int(os.getenv("FRAUDGUARD_POOL_SIZE", "0")),
                 redis_url=os.getenv("FRAUDGUARD_REDIS_URL"))
