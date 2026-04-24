import os
import json
import uuid
import hashlib
import logging
import anthropic
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime, date
from app.relevance import predict_relevance_batch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Relevant Priors API", version="1.0.0")


class Study(BaseModel):
    study_id: str
    study_description: str
    study_date: str


class Case(BaseModel):
    case_id: str
    patient_id: str
    patient_name: Optional[str] = None
    current_study: Study
    prior_studies: List[Study]


class ChallengeRequest(BaseModel):
    challenge_id: Optional[str] = None
    schema_version: Optional[int] = None
    generated_at: Optional[str] = None
    cases: List[Case]


@app.get("/")
def root():
    return {"status": "ok", "service": "relevant-priors-v1"}


@app.get("/health")
def health():
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}


@app.post("/predict")
async def predict(request: ChallengeRequest):
    request_id = str(uuid.uuid4())[:8]
    total_priors = sum(len(c.prior_studies) for c in request.cases)
    logger.info(
        f"[{request_id}] Request received | cases={len(request.cases)} | "
        f"total_priors={total_priors} | challenge_id={request.challenge_id}"
    )

    predictions = await predict_relevance_batch(request.cases)

    logger.info(f"[{request_id}] Returning {len(predictions)} predictions")
    return {"predictions": predictions}


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(status_code=500, content={"error": str(exc)})
