from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
import pandas as pd
import joblib
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

# ── Paths (override with env vars if needed) ──────────────────────────────────
MODEL_PATH   = os.getenv("MODEL_PATH",   "powerlifting_model.pkl")
ENCODER_PATH = os.getenv("ENCODER_PATH", "label_encoder.pkl")

# ── Global model state ────────────────────────────────────────────────────────
_state: dict = {"model": None, "le": None}


def load_artifacts() -> None:
    """Load model and label encoder from disk. Raises on failure."""
    for path in (MODEL_PATH, ENCODER_PATH):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Required file '{path}' not found. "
                "Run model_training.py to generate it."
            )
    _state["model"] = joblib.load(MODEL_PATH)
    _state["le"]    = joblib.load(ENCODER_PATH)
    print(f"Model loaded from '{MODEL_PATH}'")
    print(f"Label encoder loaded from '{ENCODER_PATH}'")


# ── Lifespan: load model at startup, release at shutdown ─────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield
    _state["model"] = None
    _state["le"]    = None


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Powerlifting Performance Tier API",
    description=(
        "Predicts whether a lifter is **Low**, **Mid**, or **Elite** tier "
        "based on their competition data from the OpenPowerlifting dataset."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


# ── Request / response schemas ────────────────────────────────────────────────
class LifterInput(BaseModel):
    sex: str = Field(
        description="Lifter sex: 'M' or 'F'",
        examples=["M"],
    )
    equipment: str = Field(
        description="Equipment category: 'Raw', 'Wraps', 'Single-ply', 'Multi-ply', or 'Other'",
        examples=["Raw"],
    )
    age: float = Field(
        ge=13, le=90,
        description="Age in years",
        examples=[28.0],
    )
    bodyweight_kg: float = Field(
        gt=30, lt=300,
        description="Bodyweight in kilograms",
        examples=[83.5],
    )
    best3_squat_kg: float = Field(
        gt=0,
        description="Best successful squat in kg",
        examples=[200.0],
    )
    best3_bench_kg: float = Field(
        gt=0,
        description="Best successful bench press in kg",
        examples=[140.0],
    )
    best3_deadlift_kg: float = Field(
        gt=0,
        description="Best successful deadlift in kg",
        examples=[240.0],
    )

    @model_validator(mode="after")
    def validate_sex(self) -> "LifterInput":
        if self.sex.upper() not in ("M", "F"):
            raise ValueError("sex must be 'M' or 'F'")
        self.sex = self.sex.upper()
        return self

    def to_dataframe(self) -> pd.DataFrame:
        """Convert input to a DataFrame matching the training feature schema."""
        total_kg = self.best3_squat_kg + self.best3_bench_kg + self.best3_deadlift_kg

        # Dots formula coefficients (sex-specific)
        if self.sex == "M":
            a, b, c, d, e = -0.0000010930, 0.0007391293, -0.1918759221, 24.0900756, -307.75076
        else:
            a, b, c, d, e = -0.0000010706, 0.0005158568, -0.1126655495, 13.6175032, -57.96288

        bw = self.bodyweight_kg
        denom = a*bw**4 + b*bw**3 + c*bw**2 + d*bw + e
        dots = round(500 / denom * total_kg, 4) if denom != 0 else 0.0

        return pd.DataFrame([{
            "Age":               self.age,
            "BodyweightKg":      self.bodyweight_kg,
            "Best3SquatKg":      self.best3_squat_kg,
            "Best3BenchKg":      self.best3_bench_kg,
            "Best3DeadliftKg":   self.best3_deadlift_kg,
            "TotalKg":           total_kg,
            "Dots":              dots,
            "Sex":               self.sex,
            "Equipment":         self.equipment,
        }])


class PredictionResponse(BaseModel):
    performance_tier: str
    dots_score: float
    total_kg: float
    probabilities: dict[str, float]


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.post("/predict", response_model=PredictionResponse)
def predict(data: LifterInput):
    """
    Predict the performance tier for a powerlifter.

    Returns **Low**, **Mid**, or **Elite** along with the computed Dots score,
    total kg, and per-class probabilities.
    """
    model = _state["model"]
    le    = _state["le"]

    if model is None or le is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        df = data.to_dataframe()
        proba = model.predict_proba(df)[0]
        pred_idx = int(np.argmax(proba))
        tier = le.inverse_transform([pred_idx])[0]

        prob_dict = {
            cls: round(float(p), 4)
            for cls, p in zip(le.classes_, proba)
        }

        return PredictionResponse(
            performance_tier=tier,
            dots_score=round(df["Dots"].iloc[0], 2),
            total_kg=round(df["TotalKg"].iloc[0], 2),
            probabilities=prob_dict,
        )

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/health")
def health():
    """Returns service health and whether the model is loaded."""
    return {
        "status": "healthy",
        "model_loaded": _state["model"] is not None,
    }


@app.get("/classes")
def classes():
    """Returns the possible prediction labels."""
    le = _state["le"]
    if le is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"classes": list(le.classes_)}