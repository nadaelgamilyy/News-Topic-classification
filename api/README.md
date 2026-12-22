# AG News Topic Classifier — FastAPI backend

A small FastAPI service that serves the fine-tuned **RoBERTa-base** model from Member 3
of the NLP team project. It classifies English news text into one of four AG News
topics: **World, Sports, Business, Sci/Tech**.

## Files

| File | What it does |
| --- | --- |
| `app.py` | FastAPI application and the HTTP endpoints |
| `schemas.py` | Pydantic request and response models (typed API contract) |
| `model_loader.py` | Loads the fine-tuned model and tokenizer once, runs inference |
| `requirements.txt` | Dependencies |

## The model

The fine-tuned weights are **not** in this repository. They live in Google Drive, in the
`nlp_roberta/roberta_agnews_final` folder:

- 502.2 MB, 124.6M parameters
- Test macro-F1 **0.9500** on the shared split (101,998 / 12,750 / 12,750, seed 42)
- Tokenizer: RoBERTa byte-level BPE, `max_length = 128`

Download that folder and point `MODEL_DIR` at it.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

export MODEL_DIR=/path/to/roberta_agnews_final         # Windows: set MODEL_DIR=...
uvicorn app:app --reload
```

Interactive docs: <http://127.0.0.1:8000/docs>

## Endpoints

### `GET /health`

```json
{"status": "ok", "device": "cpu"}
```

### `GET /model-info`

Returns the model name, the label list, `max_length`, the device and the parameter count.
`loaded` is `false` until the weights are found, so this also works as a configuration check.

### `POST /predict`

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Lehman in Talks to Buy UK Hedge Fund"}'
```

```json
{
  "label": 2,
  "label_name": "Business",
  "confidence": 0.9812,
  "probabilities": {"World": 0.0041, "Sports": 0.0009, "Business": 0.9812, "Sci/Tech": 0.0138}
}
```

### `POST /predict/batch`

```bash
curl -X POST http://127.0.0.1:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Arsenal beat Chelsea 2-1", "Intel launches a new processor"]}'
```

Up to 64 texts per request. Returns the same fields per item plus `count`.

## Notes

- The model loads lazily on the first prediction and stays in memory, so the first call is
  slower than the rest.
- If the weights folder is missing, `/predict` returns HTTP 503 with the expected path
  instead of crashing the server.
- `device` is chosen automatically: CUDA when available, otherwise CPU.
