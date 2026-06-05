from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import pandas as pd
import joblib
import os

MODEL_PATH = "powerlifting_model.pkl"
ENCODER_PATH = "label_encoder.pkl"

model = joblib.load(MODEL_PATH)
le = joblib.load(ENCODER_PATH)
print("Model loaded")

app = FastAPI(title="Powerlifting Performance API")

class LifterInput(BaseModel):
    sex: str
    equipment: str
    age: float
    bodyweight_kg: float
    best3_squat_kg: float
    best3_bench_kg: float
    best3_deadlift_kg: float

@app.post("/predict")
def predict(data: LifterInput):
    total_kg = data.best3_squat_kg + data.best3_bench_kg + data.best3_deadlift_kg
    
    if data.sex.upper() == "M":
        a, b, c, d, e = -0.0000010930, 0.0007391293, -0.1918759221, 24.0900756, -307.75076
    else:
        a, b, c, d, e = -0.0000010706, 0.0005158568, -0.1126655495, 13.6175032, -57.96288
    
    bw = data.bodyweight_kg
    denom = a*bw**4 + b*bw**3 + c*bw**2 + d*bw + e
    wilks = round(500 / denom * total_kg, 4) if denom != 0 else 0.0
    
    df = pd.DataFrame([{
        "Age": data.age,
        "BodyweightKg": data.bodyweight_kg,
        "BestSquatKg": data.best3_squat_kg,
        "BestBenchKg": data.best3_bench_kg,
        "BestDeadliftKg": data.best3_deadlift_kg,
        "TotalKg": total_kg,
        "Wilks": wilks,
        "Sex": data.sex.upper(),
        "Equipment": data.equipment,
    }])
    
    proba = model.predict_proba(df)[0]
    pred_idx = int(np.argmax(proba))
    tier = le.inverse_transform([pred_idx])[0]
    
    return {
        "performance_tier": tier,
        "wilks_score": wilks,
        "total_kg": total_kg,
        "probabilities": {cls: round(float(p), 4) for cls, p in zip(le.classes_, proba)}
    }
