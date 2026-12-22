"""Loads the fine-tuned RoBERTa-base AG News classifier once and keeps it in memory.

torch and transformers are imported lazily so the service starts, and /health and
/model-info answer, even before those heavy packages are installed.
"""
import os
from functools import lru_cache

MODEL_DIR = os.environ.get(
    "MODEL_DIR",
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "models", "roberta_base")
    )
)
MAX_LEN = 128
LABELS = ["World", "Sports", "Business", "Sci/Tech"]
MODEL_NAME = "RoBERTa-base"


def get_device() -> str:
    """Use the GPU when one is available, otherwise CPU."""
    try:
        import torch
    except ModuleNotFoundError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def load():
    """Load the tokenizer and model from MODEL_DIR. Raises a clear error if missing."""
    if not os.path.isdir(MODEL_DIR):
        raise FileNotFoundError(
            f"Model directory '{MODEL_DIR}' not found. Download the fine-tuned folder "
            f"(roberta_agnews_final) from Drive and set MODEL_DIR to its path, e.g. "
            f"MODEL_DIR=/path/to/roberta_agnews_final uvicorn app:app"
        )
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("roberta-base")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.to(get_device())
    model.eval()
    return tokenizer, model


def parameter_count_m() -> float:
    _, model = load()
    return round(sum(p.numel() for p in model.parameters()) / 1e6, 1)


def predict(texts):
    """Return a list of (label_index, probability_list) for the given texts."""
    import torch

    tokenizer, model = load()
    enc = tokenizer(
        list(texts),
        truncation=True,
        max_length=MAX_LEN,
        padding=True,
        return_tensors="pt",
    ).to(get_device())
    with torch.no_grad():
        logits = model(**enc).logits
    probs = torch.softmax(logits, dim=-1).cpu().tolist()
    return [(int(max(range(len(p)), key=p.__getitem__)), p) for p in probs]
