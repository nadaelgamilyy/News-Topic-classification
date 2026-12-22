"""FastAPI backend for the fine-tuned RoBERTa-base AG News topic classifier.

Run:
    uvicorn app:app --reload
Docs:
    http://127.0.0.1:8000/docs
"""
from fastapi import FastAPI, HTTPException

import model_loader
from schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    Health,
    ModelInfo,
    Prediction,
    PredictRequest,
)

app = FastAPI(
    title="AG News Topic Classifier",
    version="1.0.0",
    description="Serves the fine-tuned RoBERTa-base model (Member 3) for 4-class AG News "
                "topic classification: World, Sports, Business, Sci/Tech.",
)


def _to_prediction(label: int, probs):
    return Prediction(
        label=label,
        label_name=model_loader.LABELS[label],
        confidence=round(float(probs[label]), 4),
        probabilities={name: round(float(p), 4)
                       for name, p in zip(model_loader.LABELS, probs)},
    )


@app.get("/health", response_model=Health)
def health():
    """Cheap liveness check that does not load the model."""
    return Health(status="ok", device=model_loader.get_device())


@app.get("/model-info", response_model=ModelInfo)
def model_info():
    """Metadata about the served model."""
    try:
        params = model_loader.parameter_count_m()
        loaded = True
    except (FileNotFoundError, ModuleNotFoundError):
        params = 0.0
        loaded = False
    return ModelInfo(
        model_name=model_loader.MODEL_NAME,
        model_dir=model_loader.MODEL_DIR,
        labels=model_loader.LABELS,
        num_labels=len(model_loader.LABELS),
        max_length=model_loader.MAX_LEN,
        device=model_loader.get_device(),
        parameters_m=params,
        loaded=loaded,
    )


@app.post("/predict", response_model=Prediction)
def predict(request: PredictRequest):
    """Classify one piece of text."""
    try:
        label, probs = model_loader.predict([request.text])[0]
    except (FileNotFoundError, ModuleNotFoundError) as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return _to_prediction(label, probs)


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(request: BatchPredictRequest):
    """Classify several texts in one call."""
    try:
        results = model_loader.predict(request.texts)
    except (FileNotFoundError, ModuleNotFoundError) as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    predictions = [_to_prediction(label, probs) for label, probs in results]
    return BatchPredictResponse(predictions=predictions, count=len(predictions))
