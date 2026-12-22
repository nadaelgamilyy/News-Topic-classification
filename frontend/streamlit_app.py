import json
import os
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = ["World", "Sports", "Business", "Sci/Tech"]
LABEL_ICONS = {
    "World": "🌍 World",
    "Sports": "⚽ Sports",
    "Business": "💼 Business",
    "Sci/Tech": "💻 Sci/Tech",
}

MODEL_CANDIDATES = {
    "ELECTRA-small (Member 5)": [
        "models/electra_small",
        "electra_small_agnews_final",
        "electra_small_agnews",
    ],
    "DistilBERT (Member 1)": ["models/distilbert", "distilbert_agnews_final"],
    "BERT-base (Member 2)": ["models/bert_base", "bert_base_agnews_final"],
    "RoBERTa-base (Member 3)": ["models/roberta_base", "roberta_base_agnews_final"],
    "ALBERT (Member 4)": ["models/albert", "albert_agnews_final"],
}

SAMPLE_NEWS = {
    "World": "United Nations delegates met in Geneva on Monday to negotiate a new international climate and trade agreement.",
    "Sports": "The striker scored two late goals in stoppage time to secure the championship title for his club.",
    "Business": "Quarterly earnings beat Wall Street expectations as retail sales and tech stocks pushed the market higher.",
    "Sci/Tech": "Researchers unveiled a new open-source AI chip architecture that reduces neural network inference energy by 40 percent.",
}


def discover_available_models():
    available = {}
    for display_name, paths in MODEL_CANDIDATES.items():
        for p in paths:
            if os.path.isdir(p) and os.path.exists(os.path.join(p, "config.json")):
                available[display_name] = p
                break
    return available


@st.cache_resource(show_spinner="Loading model...")
def load_model_and_tokenizer(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    return tokenizer, model, device


def predict_text(text: str, tokenizer, model, device: str):
    t0 = time.perf_counter()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().tolist()
    latency_ms = (time.perf_counter() - t0) * 1000
    pred_idx = int(torch.argmax(logits, dim=-1).item())
    return LABELS[pred_idx], probs, latency_ms


def load_metrics_table():
    rows = []
    search_dirs = [Path("models/results"), Path(".")]
    seen_files = set()
    for d in search_dirs:
        if not d.exists():
            continue
        for f in sorted(d.glob("*_metrics.json")):
            if f.name in seen_files:
                continue
            seen_files.add(f.name)
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                rows.append(
                    {
                        "Model": data.get("model", f.stem),
                        "Accuracy": round(float(data.get("accuracy", 0)), 4),
                        "Macro-F1": round(float(data.get("macro_f1", 0)), 4),
                        "Inference (ms)": round(float(data.get("inference_ms_per_sample", 0)), 2),
                        "Size (MB)": round(float(data.get("size_mb", 0)), 1),
                    }
                )
            except Exception:
                pass
    return pd.DataFrame(rows)


st.set_page_config(page_title="AG News Topic Classifier", page_icon="📰", layout="centered")
st.title("📰 AG News Topic Classifier")
st.caption("Classify news articles into **World**, **Sports**, **Business**, or **Sci/Tech**.")

available_models = discover_available_models()

with st.sidebar:
    st.header("Model Settings")
    if available_models:
        selected_label = st.selectbox("Choose Model", list(available_models.keys()))
        model_path = available_models[selected_label]
        st.success(f"Loaded from `{model_path}`")
    else:
        st.warning("No local model folder found. Place your trained model in `models/electra_small`.")
        model_path = st.text_input("Model path", value="models/electra_small")

    st.divider()
    st.subheader("Quick Samples")
    for topic, sample in SAMPLE_NEWS.items():
        if st.button(f"Try {LABEL_ICONS[topic]}"):
            st.session_state["news_input"] = sample

user_text = st.text_area(
    "Enter a news headline or article:",
    key="news_input",
    height=140,
    placeholder="Type or paste a news headline/article here...",
)

if st.button("Classify News", type="primary"):
    if not user_text.strip():
        st.error("Please enter some text first.")
    elif not os.path.isdir(model_path) and "/" not in model_path:
        st.error(f"Model directory `{model_path}` not found.")
    else:
        tokenizer, model, device = load_model_and_tokenizer(model_path)
        pred_label, probs, latency_ms = predict_text(user_text, tokenizer, model, device)

        col1, col2, col3 = st.columns(3)
        col1.metric("Predicted Topic", LABEL_ICONS[pred_label])
        col2.metric("Confidence", f"{max(probs) * 100:.2f}%")
        col3.metric("Inference Time", f"{latency_ms:.1f} ms")

        prob_df = pd.DataFrame({"Topic": LABELS, "Confidence (%)": [round(p * 100, 2) for p in probs]})
        st.bar_chart(prob_df.set_index("Topic"))

metrics_df = load_metrics_table()
if not metrics_df.empty:
    with st.expander("Saved Model Comparison Metrics"):
        st.dataframe(metrics_df, hide_index=True)