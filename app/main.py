import os
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/model.joblib")
model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
    yield


app = FastAPI(title="API de Inferencia MLOps", version="1.0.0", lifespan=lifespan)


class PredictionRequest(BaseModel):
    edad: int = Field(..., ge=18, le=100)
    ingresos_mensuales: float = Field(..., gt=0)
    deuda_actual: float = Field(..., ge=0)
    historial_crediticio: int = Field(..., ge=0, le=1)


@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model is not None}


@app.post("/predict")
def predict(payload: PredictionRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Modelo no disponible en el servidor.")
    df_input = pd.DataFrame([payload.model_dump()])
    prediction = int(model.predict(df_input)[0])
    probability = float(model.predict_proba(df_input)[0][1])
    return {"prediction": prediction, "probability": round(probability, 4)}
