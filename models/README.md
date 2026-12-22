# Saved Models

The fine-tuned model weights are too large for GitHub (a BERT-base model is about 440 MB, and GitHub rejects files over 100 MB), so they are stored on Google Drive. This folder keeps only the small results files in `results/`.

Each model folder on Drive holds the weights (`model.safetensors`), the configuration (`config.json`) and the tokenizer files, so it loads directly with Hugging Face `from_pretrained`.

## Download Links

| Model | Size | Drive folder | Put the files in | Test macro-F1 |
| --- | --- | --- | --- | --- |
| DistilBERT | 268.6 MB | _link to add_ | `models/distilbert/` | 0.9447 |
| BERT-base | 438.7 MB | _link to add_ | `models/bert_base/` | 0.9476 |
| RoBERTa-base | 502.2 MB | _link to add_ | `models/roberta_base/` | 0.9500 |
| ALBERT | 49.0 MB | [Drive folder](https://drive.google.com/drive/folders/1slo-25Jr289orOtZn6Mv7FelVCy1LibE?usp=drive_link) | `models/albert/` | 0.9444 |
| ELECTRA-small | 54.9 MB | `config.json` and the tokenizer files are in `models/electra_small/`; the weights are [`model.safetensors` on Drive](https://drive.google.com/file/d/1oQjqUNwK-dtIYg9ZaL-M0CMxNTKNPln2/view?usp=sharing) | `models/electra_small/` | 0.9414 |

All links must be set to "Anyone with the link can view".

**Folder names matter.** The Streamlit app and the live client only recognize the folder names in the "Put the files in" column.

**Copy the files, not the folder.** Open the downloaded folder until you see `config.json` and copy its contents into the target folder. After copying, `config.json` and `model.safetensors` must sit directly inside it. The RoBERTa-base folder on Drive contains a second folder with the same name, and the files you need are in the inner one.

The weights and tokenizer files are excluded from Git (see `.gitignore`), so the files you copy in will not show up as changes.

## Loading a Model

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

MODEL_DIR = "models/bert_base"
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).eval()

text = "Stocks rallied on Wall Street after the central bank held rates."
inputs = tok(text, return_tensors="pt", truncation=True, max_length=128)
with torch.no_grad():
    probs = torch.softmax(model(**inputs).logits, dim=-1)[0]

LABELS = ["World", "Sports", "Business", "Sci/Tech"]
print(LABELS[int(probs.argmax())], float(probs.max()))
```

The label order is the same for every model: 0 World, 1 Sports, 2 Business, 3 Sci/Tech.

## Other Saved Files (Google Drive only)

| File | What it is |
| --- | --- |
| `roberta_int8_state.pt` | Quantized RoBERTa-base weights (242 MB), written by `notebooks/08_quantization.ipynb`. It is a PyTorch state dictionary, rebuilt by quantizing the original model again and loading it. |
| `preds_fp32.npy` | The original RoBERTa-base predictions on the full test set, saved so the 51-minute evaluation is not repeated |

## Results Files

`results/` holds one JSON file per model with the test accuracy, precision, recall, macro-F1, parameters, model size, training time and inference time. The model notebooks write them, and `notebooks/06_model_comparison.ipynb` and the Streamlit app read them.

| File | Written by |
| --- | --- |
| `results/baseline_metrics.json` | `00_data_eda_baseline.ipynb` |
| `results/distilbert_metrics.json` | `01_distilbert.ipynb` |
| `results/bert_base_metrics.json` | `02_bert_base.ipynb` |
| `results/roberta_base_metrics.json` | `03_roberta_base.ipynb` |
| `results/albert_metrics.json` | `04_albert.ipynb` |
| `results/electra_small_metrics.json` | `05_electra_small.ipynb` |
| `results/distilbert_lora_metrics.json` | `bonus_distilbert_lora.ipynb` |
| `results/roberta_quantized_metrics.json` | `08_quantization.ipynb` |

## ELECTRA-small weights
Download [model.safetensors](https://drive.google.com/file/d/1oQjqUNwK-dtIYg9ZaL-M0CMxNTKNPln2/view?usp=sharing) and place it in `models/electrasmall/`.
