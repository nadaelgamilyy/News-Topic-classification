"""Shared helpers for the explainability and error-analysis notebook."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lime.lime_text import LimeTextExplainer
from sklearn.metrics import classification_report, confusion_matrix

LABELS = ["World", "Sports", "Business", "Sci/Tech"]
SEED = 42
MAX_LEN = 128


def load_model(path, device="cpu"):
    """Load a saved tokenizer and classifier, and check the label order."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    saved = [model.config.id2label[i] for i in range(len(LABELS))]
    assert saved == LABELS, f"Unexpected label order in {path}: {saved}"
    return tok, model


def make_predict_proba(tok, model, batch_size=64):
    """Return a function mapping a list of texts to class probabilities."""
    import torch

    def predict_proba(texts):
        texts, out = list(texts), []
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], truncation=True, max_length=MAX_LEN,
                      padding=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                logits = model(**enc).logits
            out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        return np.vstack(out)

    return predict_proba


def per_class_table(y_true, y_pred):
    """Precision, recall, F1 and support for each class."""
    rep = classification_report(y_true, y_pred, labels=range(len(LABELS)),
                                target_names=LABELS, output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T.loc[LABELS]


def confused_pairs(y_true, y_pred):
    """All (true, predicted) mistakes, most frequent first."""
    df = pd.DataFrame({"true": [LABELS[i] for i in y_true],
                       "pred": [LABELS[i] for i in y_pred]})
    wrong = df[df.true != df.pred]
    return (wrong.value_counts().rename("errors").reset_index()
            .assign(share_of_errors=lambda d: (d.errors / len(wrong)).round(3)))


def plot_confusion(y_true, y_pred, title, save_path):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(LABELS)))
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()


def explain(text, predict_proba, true_id, model_name, save_path, num_samples=1000):
    """LIME bar chart for the predicted class (and the true class if wrong)."""
    probs = predict_proba([text])[0]
    pred_id = int(probs.argmax())
    class_ids = [pred_id] if pred_id == true_id else [pred_id, int(true_id)]

    # A fresh seeded explainer makes each explanation reproducible on its own.
    explainer = LimeTextExplainer(class_names=LABELS, random_state=SEED)
    exp = explainer.explain_instance(text, predict_proba, labels=class_ids,
                                     num_features=8, num_samples=num_samples)

    fig, axes = plt.subplots(1, len(class_ids), figsize=(6 * len(class_ids), 4), squeeze=False)
    for ax, c in zip(axes[0], class_ids):
        words, weights = zip(*exp.as_list(label=c)[::-1])
        ax.barh(words, weights, color=["#2a9d8f" if w > 0 else "#e76f51" for w in weights])
        ax.set_title(f"Weights for '{LABELS[c]}' (p={probs[c]:.2f})")
    fig.suptitle(f"{model_name} | true: {LABELS[true_id]} | predicted: {LABELS[pred_id]}")
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.show()

    return {"model": model_name, "true": LABELS[true_id], "pred": LABELS[pred_id],
            "confidence": round(float(probs[pred_id]), 3),
            "words_for_prediction": ", ".join(w for w, s in exp.as_list(label=pred_id) if s > 0)}
