import json
import logging
from contextlib import asynccontextmanager
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("api")
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = joblib.load("model.joblib")  # load once at startup
    with open("metrics.json") as f:
        state["metrics"] = json.load(f)
    yield
    state.clear()


app = FastAPI(title="Missed Appointment API", version="1.0.0", lifespan=lifespan)


class Patient(BaseModel):
    age: Optional[float] = Field(None, ge=0, le=120, examples=[40])
    sex: Literal["F", "M"] = "F"
    ward: Literal["Outpatients", "Maternity", "Paediatrics"] = "Outpatients"
    transport: Optional[Literal["Walk", "Bus", "Motorbike", "Car"]] = None
    distance_km: Optional[float] = Field(None, ge=0, examples=[8.5])
    monthly_income: Optional[float] = Field(None, ge=0, examples=[200])
    days_waited: float = Field(..., ge=0, examples=[30])
    prev_missed: int = Field(..., ge=0, examples=[2])
    has_phone: Literal["Yes", "No"] = "Yes"
    sms_reminder: Literal["Yes", "No"] = "No"


class Prediction(BaseModel):
    probability_missed: float
    risk: Literal["low", "medium", "high"]


def risk_label(p: float) -> str:
    return "high" if p >= 0.6 else "medium" if p >= 0.35 else "low"


def to_frame(patients):
    """Build the input table. None becomes NaN so the pipeline imputes it."""
    df = pd.DataFrame([p.model_dump() for p in patients])
    return df.astype(object).where(df.notna(), np.nan)


@app.get("/health")
def health():
    return {"status": "ok", "model_metrics": state["metrics"]}


@app.post("/predict", response_model=Prediction)
def predict(patient: Patient):
    row = to_frame([patient])
    p = float(state["model"].predict_proba(row)[0, 1])
    log.info("prediction=%.3f input=%s", p, patient.model_dump())
    return Prediction(probability_missed=round(p, 3), risk=risk_label(p))


@app.post("/predict-batch", response_model=list[Prediction])
def predict_batch(patients: list[Patient]):
    rows = to_frame(patients)
    probs = state["model"].predict_proba(rows)[:, 1]
    return [Prediction(probability_missed=round(float(p), 3), risk=risk_label(float(p)))
            for p in probs]