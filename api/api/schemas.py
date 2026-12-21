"""Request and response models for the AG News classifier API."""
from typing import List
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="A news headline or article text.")


class BatchPredictRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=64,
                             description="Up to 64 texts in one request.")


class Prediction(BaseModel):
    label: int = Field(..., description="Predicted class index.")
    label_name: str = Field(..., description="Predicted class name.")
    confidence: float = Field(..., description="Probability of the predicted class.")
    probabilities: dict = Field(..., description="Probability for every class.")


class BatchPredictResponse(BaseModel):
    predictions: List[Prediction]
    count: int


class ModelInfo(BaseModel):
    model_name: str
    model_dir: str
    labels: List[str]
    num_labels: int
    max_length: int
    device: str
    parameters_m: float
    loaded: bool


class Health(BaseModel):
    status: str
    device: str
