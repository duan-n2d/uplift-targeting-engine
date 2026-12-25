"""Batch scoring API: features in, uplift score and a targeting decision out.

The decision uses a *population* threshold (the score quantile measured on the validation
split), so a customer's decision does not depend on who else is in the request.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ute import config, drift
from ute.policy import Candidate, decide

MAX_ROWS = 50_000


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str | None = None
    f0: float
    f1: float
    f2: float
    f3: float
    f4: float
    f5: float
    f6: float
    f7: float
    f8: float
    f9: float
    f10: float
    f11: float

    @field_validator(*config.FEATURES)
    @classmethod
    def _finite(cls, v):
        if not np.isfinite(v):
            raise ValueError("features must be finite")
        return v


class ScoreRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1)
    budget: float = Field(0.2, gt=0.0, le=1.0, description="share of the base to target")

    @field_validator("customers")
    @classmethod
    def _limit(cls, v):
        if len(v) > MAX_ROWS:
            raise ValueError(f"at most {MAX_ROWS} customers per request")
        return v


class Scored(BaseModel):
    id: str | None
    uplift: float
    target: bool


class ScoreResponse(BaseModel):
    model: str
    budget: float
    threshold: float
    targeted: int
    results: list[Scored]


class DecisionCustomer(Customer):
    id: str
    eligible: bool
    margin_per_conversion: float = Field(ge=0)
    voucher_cost: float = Field(ge=0)
    contact_cost: float = Field(ge=0)
    features_as_of: str = Field(description="ISO timestamp before the campaign decision")

    @field_validator("margin_per_conversion", "voucher_cost", "contact_cost")
    @classmethod
    def _finite_economics(cls, v):
        if not np.isfinite(v):
            raise ValueError("economics must be finite")
        return v


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    campaign_id: str = Field(min_length=1)
    decision_at: str
    simulation_only: bool = Field(description="Must be true for the Criteo ad model")
    budget_count: int = Field(ge=0)
    holdout_share: float = Field(ge=0, lt=1)
    manual_review_below_profit: float = Field(0, ge=0)
    customers: list[DecisionCustomer] = Field(min_length=1, max_length=MAX_ROWS)

    @field_validator("holdout_share", "manual_review_below_profit")
    @classmethod
    def _finite_policy(cls, v):
        if not np.isfinite(v):
            raise ValueError("policy values must be finite")
        return v


class DecisionResponse(BaseModel):
    model: str
    model_version: str
    simulation_only: bool
    targeted: int
    review_queue: list[str]
    results: list[dict]


class MonitorRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customers: list[Customer] = Field(min_length=100, max_length=MAX_ROWS)


def model_path() -> Path:
    return Path(os.environ.get("UTE_MODEL", config.MODELS_DIR / "production.joblib"))


@lru_cache(maxsize=1)
def load_bundle(path: str) -> dict:
    return joblib.load(path)


def threshold_for(bundle: dict, budget: float) -> float:
    """Score above which a customer falls in the top ``budget`` share of the validation set."""
    q = round(1.0 - budget, 2)
    return bundle["score_quantiles"][str(q)]


app = FastAPI(title="Uplift Targeting Engine", version="0.1.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": model_path().exists()}


@app.get("/model")
def model_info() -> dict:
    b = _bundle()
    return {
        "name": b["name"],
        "outcome": b["outcome"],
        "features": b["features"],
        "created_at": b["created_at"],
        "train_rows": b["train_rows"],
        "model_version": b.get("model_version", "legacy-unversioned"),
        "effect_domain": b.get("effect_domain", "criteo_ads"),
    }


def _bundle() -> dict:
    p = model_path()
    if not p.exists():
        raise HTTPException(503, f"model not found at {p}; run `ute train` first")
    return load_bundle(str(p))


@app.post("/monitor")
def monitor(req: MonitorRequest) -> dict:
    """Read-only feature drift check; 100 rows is a floor, not a precision guarantee."""
    b = _bundle()
    reference = b.get("monitor_reference")
    if reference is None:
        raise HTTPException(503, "model bundle has no monitoring reference; retrain")
    current = np.asarray(
        [[getattr(c, f) for f in b["features"]] for c in req.customers], dtype=np.float32
    )
    if not np.isfinite(current).all():
        raise HTTPException(422, "features overflow float32 range")
    return {
        "model_version": b.get("model_version", "legacy-unversioned"),
        "reference_rows": len(reference),
        "current_rows": len(current),
        "small_sample_caveat": (
            "PSI can be noisy for small batches; this is descriptive, not causal evidence."
        ),
        "features": drift.psi_table(reference, current, b["features"]),
    }


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest) -> ScoreResponse:
    """Legacy ranking candidates; ``target`` is not a send authorization."""
    b = _bundle()
    X = np.array([[getattr(c, f) for f in b["features"]] for c in req.customers], np.float32)
    if not np.isfinite(X).all():
        raise HTTPException(422, "features overflow float32 range")
    s = b["learner"].predict_uplift(X)
    if not np.isfinite(s).all():
        raise HTTPException(503, "model produced nonfinite scores")
    thr = threshold_for(b, req.budget)
    target = s >= thr
    return ScoreResponse(
        model=b["name"],
        budget=req.budget,
        threshold=thr,
        targeted=int(target.sum()),
        results=[
            Scored(id=c.id, uplift=float(v), target=bool(d))
            for c, v, d in zip(req.customers, s, target, strict=True)
        ],
    )


@app.post("/decide", response_model=DecisionResponse)
def decision(req: DecisionRequest) -> DecisionResponse:
    """Simulate an auditable campaign decision. Criteo estimates cannot authorize retail sends."""
    from datetime import datetime

    def parse_time(value: str) -> datetime:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                raise ValueError
            return parsed
        except ValueError as exc:
            raise HTTPException(422, "timestamps require ISO 8601 timezone") from exc

    if not req.simulation_only:
        raise HTTPException(422, "Criteo ad scores support simulation only")
    decision_at = parse_time(req.decision_at)
    if any(parse_time(c.features_as_of) > decision_at for c in req.customers):
        raise HTTPException(422, "features_as_of must be at or before decision_at")
    b = _bundle()
    X = np.asarray([[getattr(c, f) for f in b["features"]] for c in req.customers], np.float32)
    if not np.isfinite(X).all():
        raise HTTPException(422, "features overflow float32 range")
    scores = b["learner"].predict_uplift(X)
    if not np.isfinite(scores).all():
        raise HTTPException(503, "model produced nonfinite scores")
    try:
        results = decide(
            [
                Candidate(
                    c.id,
                    float(s),
                    c.eligible,
                    c.margin_per_conversion,
                    c.voucher_cost,
                    c.contact_cost,
                )
                for c, s in zip(req.customers, scores, strict=True)
            ],
            req.campaign_id,
            req.budget_count,
            req.holdout_share,
            req.manual_review_below_profit,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return DecisionResponse(
        model=b["name"],
        model_version=b.get("model_version", "legacy-unversioned"),
        simulation_only=True,
        targeted=sum(r["target"] for r in results),
        review_queue=[r["id"] for r in results if r["review"]],
        results=results,
    )
