import os
import time

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = ["World", "Sports", "Business", "Sci/Tech"]

MODEL_CANDIDATES = {
    "ELECTRA-small (Member 5)": ["models/electra_small", "electra_small_agnews_final"],
    "DistilBERT (Member 1)": ["models/distilbert", "distilbert_agnews_final"],
    "BERT-base (Member 2)": ["models/bert_base", "bert_base_agnews_final"],
    "RoBERTa-base (Member 3)": ["models/roberta_base", "roberta_base_agnews_final"],
    "ALBERT (Member 4)": ["models/albert", "albert_agnews_final"],
}

_MODEL_CACHE = {}


def discover_models():
    found = {}
    for name, paths in MODEL_CANDIDATES.items():
        for p in paths:
            if os.path.isdir(p) and os.path.exists(os.path.join(p, "config.json")):
                found[name] = p
                break
    if not found:
        found["ELECTRA-small (Place trained weights in models/electra_small)"] = "models/electra_small"
    return found


def get_model(model_path: str):
    if model_path not in _MODEL_CACHE:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device).eval()
        _MODEL_CACHE[model_path] = (tokenizer, model, device)
    return _MODEL_CACHE[model_path]


AVAILABLE_MODELS = discover_models()


def predict_live(text: str, selected_model_name: str):
    if not text or not text.strip():
        return {label: 0.0 for label in LABELS}, "Start typing to see real-time predictions..."

    model_path = AVAILABLE_MODELS[selected_model_name]
    if not os.path.isdir(model_path):
        return (
            {label: 0.0 for label in LABELS},
            f"Model folder `{model_path}` not found. Extract `models/electra_small` first.",
        )

    tokenizer, model, device = get_model(model_path)
    t0 = time.perf_counter()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().tolist()
    latency_ms = (time.perf_counter() - t0) * 1000

    scores = {label: float(prob) for label, prob in zip(LABELS, probs)}
    top_label = LABELS[int(torch.argmax(logits, dim=-1).item())]
    status = f"Top Prediction: **{top_label}** ({max(probs) * 100:.1f}%) | Latency: `{latency_ms:.1f} ms` ({device.upper()})"
    return scores, status


with gr.Blocks(title="Real-Time AG News Classifier") as demo:
    gr.Markdown("# ⚡ Real-Time AG News Topic Classifier")
    gr.Markdown("Type any news headline or sentence below — predictions update **live as you type**.")

    model_selector = gr.Dropdown(
        choices=list(AVAILABLE_MODELS.keys()),
        value=list(AVAILABLE_MODELS.keys())[0],
        label="Select Model",
    )

    text_input = gr.Textbox(
        lines=4,
        label="Live News Input",
        placeholder="Start typing a news headline (e.g., 'Apple unveils new AI processor for MacBooks')...",
    )

    status_md = gr.Markdown("Start typing to see real-time predictions...")
    label_output = gr.Label(num_top_classes=4, label="Live Topic Probabilities")

    gr.Examples(
        examples=[
            ["Manchester United wins dramatic Champions League match in extra time."],
            ["Federal Reserve signals potential interest rate cut amid cooling inflation."],
            ["NASA telescope captures sharpest image yet of distant exoplanet atmosphere."],
            ["European leaders gather in Brussels for emergency energy summit."],
        ],
        inputs=text_input,
    )

    text_input.change(
        fn=predict_live,
        inputs=[text_input, model_selector],
        outputs=[label_output, status_md],
    )
    model_selector.change(
        fn=predict_live,
        inputs=[text_input, model_selector],
        outputs=[label_output, status_md],
    )

if __name__ == "__main__":
    demo.launch()