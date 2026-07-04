import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from joblib import load


# Dictionary to hold the loaded model and feature names
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the ML model, feature names, and metadata at startup
    ml_models["model"] = load("models/model.joblib")
    ml_models["feature_names"] = load("models/feature_names.joblib")
    with open("models/metadata.json", "r") as f:
        ml_models["metadata"] = json.load(f)
    yield
    # Clean up
    ml_models.clear()


app = FastAPI(
    title="ML Prediction API",
    description="Breast Cancer Classification API serving predictions from a trained scikit-learn model.",
    version="1.0.0",
    lifespan=lifespan,
)

class PredictionRequest(BaseModel):
    features: list[float]


class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    probabilities: dict[str, float]

class BatchPredictionRequest(BaseModel):
    samples: list[list[float]]


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    count: int

@app.get("/health")
async def health():
    model_loaded = "model" in ml_models
    return {"status": "healthy", "model_loaded": model_loaded}

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    model = ml_models["model"]
    feature_names = ml_models["feature_names"]

    # Validate that the request has the correct number of features
    if len(request.features) != len(feature_names):
        raise HTTPException(
            status_code=422,
            detail=f"Expected {len(feature_names)} features, got {len(request.features)}",
        )

    # Run inference
    probabilities = model.predict_proba([request.features])[0]
    prediction_idx = probabilities.argmax()

    # Map prediction index to class label
    target_names = ["malignant", "benign"]
    prediction_label = target_names[prediction_idx]
    confidence = float(probabilities[prediction_idx])

    return PredictionResponse(
        prediction=prediction_label,
        confidence=confidence,
        probabilities={
            "malignant": float(probabilities[0]),
            "benign": float(probabilities[1]),
        },
    )

@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    model = ml_models["model"]
    feature_names = ml_models["feature_names"]
    expected_len = len(feature_names)

    for i, sample in enumerate(request.samples):
        if len(sample) != expected_len:
            raise HTTPException(
                status_code=422,
                detail=f"Sample {i}: expected {expected_len} features, got {len(sample)}",
            )

    all_probabilities = model.predict_proba(request.samples)
    target_names = ["malignant", "benign"]

    predictions = []
    for probs in all_probabilities:
        prediction_idx = probs.argmax()
        predictions.append(
            PredictionResponse(
                prediction=target_names[prediction_idx],
                confidence=float(probs[prediction_idx]),
                probabilities={
                    "malignant": float(probs[0]),
                    "benign": float(probs[1]),
                },
            )
        )

    return BatchPredictionResponse(predictions=predictions, count=len(predictions))


@app.get("/model/info")
async def model_info():
    return ml_models["metadata"]

