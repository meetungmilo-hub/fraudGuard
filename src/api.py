"""Local, single-transaction inference for the frozen Phase 4 PaySim decision."""
from contextlib import asynccontextmanager
from math import isfinite
from pathlib import Path
from typing import Annotated, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from src.features import INPUTS

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "phase4_selection.joblib"
Money = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Transaction(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    step: int = Field(ge=1, le=2**63 - 1)
    type: Literal["TRANSFER", "CASH_OUT"]
    amount: Money
    oldbalanceOrg: Money | None
    oldbalanceDest: Money | None


class Prediction(BaseModel):
    score: float = Field(ge=0, le=1)
    threshold: float
    alert: bool
    model: str
    version: str


def create_app(path: Path = MODEL_PATH) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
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
        yield

    app = FastAPI(title="FraudGuard", version="1.0.0", lifespan=lifespan,
                  description="Offline PaySim model served locally. Alerts are simulation results.")

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        # Avoid echoing raw values, including non-JSON floats, in error responses.
        return JSONResponse(status_code=422, content={"detail": [
            {"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()
        ]})

    @app.get("/health")
    def health():
        return {"status": "ready", "model": app.state.decision.name, "version": app.state.version}

    @app.post("/v1/predict", response_model=Prediction)
    def predict(transaction: Transaction):
        decision = app.state.decision
        row = pd.DataFrame([transaction.model_dump()], columns=INPUTS)
        try:
            score = float(decision.score(row)[0])
        except (ValueError, OverflowError) as exc:
            raise HTTPException(422, "Cannot compute finite transaction features") from exc
        if not isfinite(score) or not 0 <= score <= 1:
            raise HTTPException(500, "Invalid model score")
        return Prediction(score=score, threshold=decision.threshold,
                          alert=score >= decision.threshold, model=decision.name,
                          version=app.state.version)

    return app


app = create_app()
