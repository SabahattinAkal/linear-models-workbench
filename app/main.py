"""Inference API for committed workbench models."""

from __future__ import annotations

import os
from functools import lru_cache

import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Linear Models Workbench", version="1.0.0")


class Vector(BaseModel):
    values: list[float]


@lru_cache
def regression_bundle() -> dict:
    return joblib.load(os.getenv("REGRESSION_MODELS", "artifacts/demo/regression-models.joblib"))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict/{model_name}")
def predict(model_name: str, vector: Vector) -> dict[str, float]:
    bundle = regression_bundle()
    if model_name not in bundle["models"]:
        raise ValueError(f"unknown model: {model_name}")
    values = bundle["scaler"].transform(np.asarray(vector.values, dtype=float)[None, :])
    return {"prediction": float(bundle["models"][model_name].predict(values)[0])}
