# News-Topic-classification# AG News Topic Classification with Pretrained Transformers

Basic of AI Skills, NLP track, project idea 10 (News Topic Classification).

We fine-tune five pretrained Hugging Face models (DistilBERT, BERT-base, RoBERTa-base, ALBERT and ELECTRA-small) to classify news articles into four topics: **World, Sports, Business and Sci/Tech**. Every model is compared against a TF-IDF + Logistic Regression baseline on the same data split, with the same seed and a comparable training budget, using accuracy, macro-averaged precision, recall and F1, confusion matrices, model size, training time and inference time. We also analyse the models' errors, explain predictions with LIME, and add bonus features: a FastAPI backend, a Streamlit front end, a live client, LoRA and quantization.

## Contents

1. [Dataset](#dataset)
2. [Models and Training Settings](#models-and-training-settings)
3. [Repository Structure](#repository-structure)
4. [Setup and How to Run](#setup-and-how-to-run)
5. [Results](#results)
6. [Error Analysis and Explainability](#error-analysis-and-explainability)
7. [Bonus Features](#bonus-features)
8. [Saved Models](#saved-models)
9. [Team Roles](#team-roles)

## Dataset

**Source:** AG News, from the Hugging Face Hub ([fancyzhx/ag_news](https://huggingface.co/datasets/fancyzhx/ag_news)). It contains news article titles and descriptions in four balanced classes: 0 World, 1 Sports, 2 Business, 3 Sci/Tech.

**Our dataset variant.** The official 120,000 training and 7,600 test articles were merged into one file (127,600 articles) and re-split by us, so our scores are not directly comparable to published AG News results. The preparation is in `notebooks/00_data_eda_baseline.ipynb`:

1. **Cleaning:** HTML entities are unescaped, stray backslashes are replaced by spaces and repeated whitespace is collapsed. No lowercasing or stopword removal is applied to the text itself, because the transformer tokenizers handle casing, and the baseline removes stopwords inside its vectorizer.
2. **Duplicates:** after cleaning, 87 duplicate texts and 15 texts that appear with different labels were found. Every row of the 15 conflicting texts (30 rows) was dropped, and the other 72 duplicates were reduced to one copy. This leaves **127,498 articles** (102 removed).
3. **Split:** 80 / 10 / 10, stratified by class, seed 42.

| Split | Articles | Per class |
| --- | --- | --- |
| Train | 101,998 | 25,489 to 25,508 |
| Validation | 12,750 | 3,186 to 3,189 |
| Test | 12,750 | 3,186 to 3,189 |

No text appears in more than one split, and the classes are balanced, so no resampling or class weighting is used. Articles average 38 words (95th percentile 53), so transformer inputs are truncated at 128 tokens, which cuts fewer than 1% of articles.

The files are in `data/splits/` (`splits.zip` holding `train.csv`, `val.csv` and `test.csv`) and are loaded by every notebook, so all models are trained and tested on exactly the same rows. See [`data/README.md`](data/README.md).

## Models and Training Settings

| # | Model | Checkpoint | Notebook |
| --- | --- | --- | --- |
| 0 | TF-IDF + Logistic Regression (baseline) | n/a | `00_data_eda_baseline.ipynb` |
| 1 | DistilBERT | `distilbert-base-uncased` | `01_distilbert.ipynb` |
| 2 | BERT-base | `bert-base-uncased` | `02_bert_base.ipynb` |
| 3 | RoBERTa-base | `roberta-base` | `03_roberta_base.ipynb` |
| 4 | ALBERT | `albert-base-v2` | `04_albert.ipynb` |
| 5 | ELECTRA-small | `google/electra-small-discriminator` | `05_electra_small.ipynb` |

**Shared protocol (fair comparison)**

| Setting | Value |
| --- | --- |
| Data | the same train / validation / test files for every model |
| Seed | 42 (Python, NumPy, PyTorch and the Hugging Face Trainer) |
| Maximum sequence length | 128 tokens |
| Batch size | 32 |
| Epochs | 3 |
| Weight decay | 0.01 |
| Precision | fp16 on a Google Colab T4 GPU |
| Learning rate search | one epoch on a random 20% of the training set, scored by validation macro-F1 |
| Model selection | best epoch by validation macro-F1 |
| Test set | used once, for the final evaluation only |
| Inference timing | batch size 1, CPU, first 1,000 test articles, 20 warm-up predictions |

**Learning rate grids.** DistilBERT, BERT-base and RoBERTa-base searched 1e-5, 2e-5 and 5e-5. Two models added values to their grid: ALBERT also tried 3e-5, and ELECTRA-small also tried 1e-4, because small models usually prefer higher learning rates. ELECTRA-small's best value was 1e-4, so it is the one model whose chosen rate lies outside the shared grid.

**Baseline:** TF-IDF features (unigrams and bigrams, 100,000 features, sublinear term frequency, English stopwords removed) with Logistic Regression (C = 5, max_iter = 1000), fitted on the training split only.

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── data/
│   ├── README.md
│   ├── Raw/combined_dataset.zip        merged official train + test (127,600 articles)
│   └── splits/splits.zip               train.csv, val.csv, test.csv
├── notebooks/
│   ├── 00_data_eda_baseline.ipynb      EDA, cleaning, split, TF-IDF baseline
│   ├── 01_distilbert.ipynb
│   ├── 02_bert_base.ipynb
│   ├── 03_roberta_base.ipynb
│   ├── 04_albert.ipynb
│   ├── 05_electra_small.ipynb
│   ├── 06_model_comparison.ipynb       comparison table, charts, trade-offs
│   ├── 07_explainability_errors.ipynb  LIME and error analysis (RoBERTa vs ALBERT)
│   ├── 08_quantization.ipynb           bonus: int8 quantization of RoBERTa-base
│   ├── bonus_distilbert_lora.ipynb     bonus: LoRA on DistilBERT
│   └── explain_utils.py                helper functions used by notebook 07
├── models/
│   ├── README.md                       download links for the saved models
│   └── results/                        <model>_metrics.json for every model
├── api/                                FastAPI backend (bonus)
├── frontend/                           Streamlit front end and live client (bonus)
└── docs/
    ├── team_roles.md
    ├── comparison_table.csv
    └── figures/                        confusion matrices, curves, charts, LIME examples
```

Every model notebook is a real Jupyter notebook run cell by cell, with markdown explanations and visible outputs. Each one saves its final numbers to `models/results/<model>_metrics.json`.

## Setup and How to Run

### Requirements

- Python 3.12
- A GPU for training (the notebooks were run on a free Google Colab T4). Inference and the CPU timing do not need a GPU.
- Dependencies are in `requirements.txt`.

```bash
git clone <repository-url>
cd News-Topic-classification
python -m venv .venv
.venv\Scripts\activate          # Windows (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

### Running the notebooks (Google Colab)

1. Unzip `data/splits/splits.zip` and upload `train.csv`, `val.csv` and `test.csv` to your Google Drive.
2. Open a notebook from `notebooks/` in Google Colab and set the runtime to **T4 GPU** (CPU for `08_quantization.ipynb`, because dynamic quantization only runs on CPU).
3. Set the data and model folder paths in the first cells (they read the split from Google Drive and save the trained model there), then run from the first cell to the last.
4. `00_data_eda_baseline.ipynb` rebuilds the split from `data/Raw/combined_dataset.zip`. The other notebooks only need the split files.

Training times on a T4: ELECTRA-small about 9 minutes, DistilBERT 14, RoBERTa-base 27, BERT-base 28 and ALBERT 38. The full-test evaluation of RoBERTa-base on a Colab CPU takes about 51 minutes.

### Putting the trained models in `models/`

The weights are not in the repository. Download each model folder from the links in [`models/README.md`](models/README.md) and place the files directly inside:

```
models/distilbert/      models/bert_base/      models/roberta_base/
models/albert/          models/electra_small/
```

Each folder must contain `config.json`, `model.safetensors` and the tokenizer files. The front ends only list models they find in these folders.

### Running the FastAPI backend

The API serves RoBERTa-base, the best model. From the `api/` folder:

```bash
cd api
set MODEL_DIR=..\models\roberta_base       # Mac/Linux: export MODEL_DIR=../models/roberta_base
uvicorn app:app --reload
```

Open <http://127.0.0.1:8000/docs> for the interactive Swagger page. Endpoints: `GET /health`, `GET /model-info`, `POST /predict` (one text) and `POST /predict/batch` (up to 64 texts). Details are in [`api/README.md`](api/README.md).

### Running the front end and the live client

From the repository root, with the model folders in place:

```bash
streamlit run frontend/streamlit_app.py       # opens at http://localhost:8501
python frontend/realtime_client.py            # opens at http://127.0.0.1:7860
```

The Streamlit app has a model selector, sample headlines, the predicted topic with its confidence, and the saved comparison metrics. The live client updates the prediction after every keystroke; ELECTRA-small is the most comfortable model for it on a CPU.

## Results

All numbers are on the held-out **test set** (12,750 articles) and come from `models/results/<model>_metrics.json`. Inference time is per article, batch size 1 on CPU.

| Model | Accuracy | Macro-F1 | Parameters (M) | Size (MB) | Training (min) | Inference (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| **RoBERTa-base** | **0.9500** | **0.9500** | 124.65 | 502.2 | 27.2 | 204.39 |
| BERT-base | 0.9476 | 0.9476 | 109.49 | 438.7 | 28.4 | 174.84 |
| DistilBERT | 0.9447 | 0.9447 | 66.96 | 268.6 | 13.8 | 84.03 |
| ALBERT | 0.9444 | 0.9444 | 11.69 | 49.0 | 37.8 | 177.41 |
| ELECTRA-small | 0.9413 | 0.9414 | 13.55 | 54.9 | 8.7 | 23.07 |
| TF-IDF + LR (baseline) | 0.9204 | 0.9202 | n/a | 7.3 | 0.6 | 3.61 |

The table with the same numbers is in `docs/comparison_table.csv`, and the full discussion is in `notebooks/06_model_comparison.ipynb`.

**What the comparison shows**

- **RoBERTa-base is the most accurate**, but its lead is thin: 0.24 points over BERT-base (about 30 test articles), while being 1.14 times larger and 1.17 times slower. The five transformers are separated by only 0.86 points, so the dataset is close to saturated for this family of models, and the cost of a model matters about as much as its architecture.
- **Every transformer beats the baseline** by 2.1 to 3.0 points of macro-F1, but is 6 to 57 times slower per article.
- **ELECTRA-small is the efficiency winner.** It gives up 0.86 points against RoBERTa-base but is 9 times smaller, 9 times faster and trains 3 times faster.
- **DistilBERT is the middle ground:** 0.0029 below BERT-base at about 60% of its size and half of its inference time.
- **ALBERT has the smallest file but not the fastest model.** Weight sharing between layers saves storage (49 MB) and not computation, so its inference time is similar to BERT-base's, and it was the slowest to train.

**Notes on reading the table**

- **Run-to-run variation.** GPU training is not perfectly deterministic even with a fixed seed. Two runs of the BERT-base notebook gave test macro-F1 of 0.9476 and 0.9488, so differences of about 0.1 to 0.2 points between models are within noise and should not be read as a strict ranking.
- **Timing depends on the machine.** Inference times were measured in different Colab sessions, so the ratios between models matter more than the absolute milliseconds. In one session the same RoBERTa-base model measured 266.5 ms instead of 204.4 ms.
- **Not comparable with published results.** Our split mixes the official train and test sets and removes duplicates.

### Confusion matrices and training curves

| Model | Confusion matrix (test) | Training curves |
| --- | --- | --- |
| DistilBERT | ![](docs/figures/confusion_matrices/distilbert_cm.png) | ![](docs/figures/training_curves/distilbert_curves.png) |
| BERT-base | ![](docs/figures/confusion_matrices/bert_cm.png) | ![](docs/figures/training_curves/bert_curves.png) |
| RoBERTa-base | ![](docs/figures/explainability/roberta_confusion.png) | ![](docs/figures/training_curves/roberta_curves.png) |
| ALBERT | ![](docs/figures/explainability/albert_confusion.png) | ![](docs/figures/training_curves/albert_curves.png) |
| ELECTRA-small | ![](docs/figures/confusion_matrices/electra_small_cm.png) | ![](docs/figures/training_curves/electra_small_curves.png) |

### Comparison charts

![Accuracy and macro-F1](docs/figures/comparison_charts/fig1_accuracy_vs_macro_f1.png)

![Size and speed trade-off](docs/figures/comparison_charts/fig2_size_speed_tradeoff.png)

## Error Analysis and Explainability

**Where the models fail.** In every model the largest confusion is **Business versus Sci/Tech**. For RoBERTa-base this pair accounts for 342 of its 638 test errors (53.6%), and for ALBERT for 359 of 706 (50.8%). Business has the lowest F1 of the four classes (0.9220 for RoBERTa-base, 0.9152 for ALBERT) and Sports the highest (0.9895 and 0.9879). RoBERTa-base makes 68 fewer errors than ALBERT, and both models are wrong on the same 481 articles, which is 75% of RoBERTa-base's errors, so many of these articles are probably ambiguous or mislabeled. For BERT-base, 332 of its 668 errors are Business/Sci/Tech confusions, and 350 of its 668 errors were made with a confidence above 0.95, so the model's confidence is a weak warning sign. Reading the most confident mistakes shows that many are ambiguous articles (a consumer electronics product labelled Business) or likely label noise in the original dataset (a gymnast's exhibition tour labelled Business), so part of the remaining 5% error is a limit of the data itself.

The error analysis was run again for the ALBERT comparison, which gave it 706 errors, a few more than the 710 or so in its training notebook; the notebook notes that numerical precision or batching could explain a handful of predictions.

**LIME explanations.** `notebooks/07_explainability_errors.ipynb` explains the predictions of RoBERTa-base and ALBERT on the **same ten articles**, so the explanations can be compared. The set holds one article per class that both models get right (examples 0 to 3), Business/Sci/Tech mistakes made by one or both models (examples 4 to 7), and two articles that RoBERTa gets right and ALBERT gets wrong (examples 8 and 9). The articles are sampled with seed 42, not picked by hand. LIME removes words at random and fits a simple local model: green words push **towards** the class shown in the chart title and red words push **against** it. When a prediction is wrong, both the predicted and the true class are shown.

#### Example 0: World, both correct

Both models rely on *Sudanese*, *Bashir* and *Nations/UN*, which are sensible cues for World news.

<img src="docs/figures/explainability/ex0_roberta.png" alt="LIME explanation, RoBERTa-base, example 0" width="760">

<img src="docs/figures/explainability/ex0_albert.png" alt="LIME explanation, ALBERT, example 0" width="760">

#### Example 1: Sports, both correct

*pitching*, *playoffs*, *club*, *Athletics* and *Oakland* drive both predictions: baseball terms and team names.

<img src="docs/figures/explainability/ex1_roberta.png" alt="LIME explanation, RoBERTa-base, example 1" width="760">

<img src="docs/figures/explainability/ex1_albert.png" alt="LIME explanation, ALBERT, example 1" width="760">

#### Example 2: Business, both correct

RoBERTa uses *Air*, *Airlines*, *costs* and *A380*. ALBERT uses *Qantas*, *costs*, *Singapore* and *cuts*, and also gives some weight to common words such as *to* and *on*.

<img src="docs/figures/explainability/ex2_roberta.png" alt="LIME explanation, RoBERTa-base, example 2" width="760">

<img src="docs/figures/explainability/ex2_albert.png" alt="LIME explanation, ALBERT, example 2" width="760">

#### Example 3: Sci/Tech, both correct

Both use *Livewire*, *albums*, *band* and *online*. ALBERT also leans on *Reuters*, a news agency name that says nothing about the topic. The label is debatable: the story is about a band raising money through its website.

<img src="docs/figures/explainability/ex3_roberta.png" alt="LIME explanation, RoBERTa-base, example 3" width="760">

<img src="docs/figures/explainability/ex3_albert.png" alt="LIME explanation, ALBERT, example 3" width="760">

#### Example 4: Verizon (Business), RoBERTa wrong, ALBERT right

Both models are unsure (RoBERTa 0.60 Sci/Tech, ALBERT 0.56 Business). *Verizon* pushes towards Business, while *wireless* and *game* push towards Sci/Tech.

<img src="docs/figures/explainability/ex4_roberta.png" alt="LIME explanation, RoBERTa-base, example 4" width="760">

<img src="docs/figures/explainability/ex4_albert.png" alt="LIME explanation, ALBERT, example 4" width="760">

#### Example 5: BlackBerry and Bluetooth (Business), both wrong

*Bluetooth*, *users*, *uses* and *technology* push both models to Sci/Tech with high confidence. The article is about technology adoption, so the label is debatable.

<img src="docs/figures/explainability/ex5_roberta.png" alt="LIME explanation, RoBERTa-base, example 5" width="760">

<img src="docs/figures/explainability/ex5_albert.png" alt="LIME explanation, ALBERT, example 5" width="760">

#### Example 6: Chief executives (Sci/Tech), both wrong

*corporate*, *MBA* and *executives* drive Business. The text is about management and governance, so the dataset label looks doubtful.

<img src="docs/figures/explainability/ex6_roberta.png" alt="LIME explanation, RoBERTa-base, example 6" width="760">

<img src="docs/figures/explainability/ex6_albert.png" alt="LIME explanation, ALBERT, example 6" width="760">

#### Example 7: AT&T job cuts (Sci/Tech), both wrong

*Corporation*, *provider* and job-cut wording drive Business. A story about layoffs fits Business well, so this is probably label noise.

<img src="docs/figures/explainability/ex7_roberta.png" alt="LIME explanation, RoBERTa-base, example 7" width="760">

<img src="docs/figures/explainability/ex7_albert.png" alt="LIME explanation, ALBERT, example 7" width="760">

#### Example 8: Stray elephants (World), RoBERTa right, ALBERT wrong

RoBERTa relies on *India* and *Bangladesh*. ALBERT relies on *Reuters*, *elephants* and *wild*, and is confidently wrong (0.95): the agency name acts as a shortcut.

<img src="docs/figures/explainability/ex8_roberta.png" alt="LIME explanation, RoBERTa-base, example 8" width="760">

<img src="docs/figures/explainability/ex8_albert.png" alt="LIME explanation, ALBERT, example 8" width="760">

#### Example 9: File-sharing court ruling (Business), RoBERTa right, ALBERT wrong

RoBERTa uses *companies*, *appeals*, *court* and *ruling*, but also *Reuters*. ALBERT focuses on *Piracy*, *Makers* and *infringement* and predicts Sci/Tech. File sharing is a real overlap between technology and business.

<img src="docs/figures/explainability/ex9_roberta.png" alt="LIME explanation, RoBERTa-base, example 9" width="760">

<img src="docs/figures/explainability/ex9_albert.png" alt="LIME explanation, ALBERT, example 9" width="760">

In each image, the first picture is RoBERTa-base and the second is ALBERT.

**Overall:** correct predictions mostly rest on meaningful topic words. Mistakes often come from words that belong to two topics, or from doubtful labels. Some weights fall on agency names such as *Reuters* or on common words, which is a sign of shortcuts. When a probability is close to 1.00, removing single words changes little, so those weights tend to be small and less informative. LIME describes the model's behaviour near one article only, and it is not a rule the model follows everywhere. The helper functions are in `notebooks/explain_utils.py`.

## Bonus Features

| Bonus | Points | What was done | Location |
| --- | --- | --- | --- |
| Real-time client | 2 | A live page that predicts after every keystroke, with a model selector | `frontend/realtime_client.py` |
| LoRA / Quantization | 1 | Both, described below | `notebooks/bonus_distilbert_lora.ipynb`, `notebooks/08_quantization.ipynb` |
| FastAPI backend | 1 | A local service for RoBERTa-base with health, model-info, single and batch prediction, input validation and Swagger | `api/` |
| Small front end | 1 | A Streamlit app with a model selector, confidence chart and the saved metrics | `frontend/streamlit_app.py` |

The bonus total is capped at 5 points.

**LoRA (DistilBERT).** LoRA with rank 8 trains 0.74 M of the 67.7 M parameters (1.1%) and stores a 2.97 MB adapter. It reaches test macro-F1 0.9435 against 0.9447 for full fine-tuning (0.12 points lower), trains 23% faster (638 s against 829 s), and runs at about the same speed once the adapter is merged (84.6 ms against 84.0 ms).

**Quantization (RoBERTa-base).** Post-training dynamic int8 quantization shrinks the model from 498.7 MB to 242.2 MB (2.06 times smaller) and cuts the time per article from 266.5 ms to 153.0 ms (1.74 times faster), measured in the same session. On a fixed random subset of 3,000 test articles, macro-F1 moved from 0.9480 to 0.9479, and the predictions changed for 38 articles, 18 from wrong to right and 18 from right to wrong. The full-test evaluation takes about 51 minutes per model on a Colab CPU, so the quantized model was evaluated on the subset only. Results are in `models/results/roberta_quantized_metrics.json`.

## Saved Models

The model weights are too large for GitHub, so they are stored on Google Drive. The links for every model, and instructions for loading them, are in [`models/README.md`](models/README.md).

## Team Roles

| # | Member | Main model | Additional responsibility |
| --- | --- | --- | --- |
| 1 | Haidy | DistilBERT | Data preparation, shared split, EDA, baseline |
| 2 | Nada | BERT-base | GitHub repository, README, requirements, quantization |
| 3 | Nour | RoBERTa-base | Model comparison and FastAPI backend |
| 4 | Hana | ALBERT | Explainability and error analysis |
| 5 | Yomna | ELECTRA-small | Front end, live client and final report |

Detailed responsibilities and deliverables are in [`docs/team_roles.md`](docs/team_roles.md).
