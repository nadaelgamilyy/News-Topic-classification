# Data

## Source

AG News, from the Hugging Face Hub: [fancyzhx/ag_news](https://huggingface.co/datasets/fancyzhx/ag_news). It contains news article titles and descriptions in four topics, with the label order used throughout this project:

| Label | Topic |
| --- | --- |
| 0 | World |
| 1 | Sports |
| 2 | Business |
| 3 | Sci/Tech |

## Files

| File | Content |
| --- | --- |
| `Raw/combined_dataset.zip` | The official AG News training set (120,000 articles) and test set (7,600 articles) merged into one file, 127,600 articles in total, with 31,900 per class |
| `splits/splits.zip` | The final shared split: `train.csv`, `val.csv` and `test.csv` |

Unzip `splits/splits.zip` before use. Each CSV has three columns:

| Column | Meaning |
| --- | --- |
| `text` | Cleaned article text (title and description joined) |
| `label` | Class index, 0 to 3 |
| `label_name` | Class name |

## How the split was made

The preparation is in `notebooks/00_data_eda_baseline.ipynb`.

1. **Merge.** The official train and test sets were merged, so the official test set is not kept separate. Our scores are therefore not directly comparable to published AG News results.
2. **Clean.** HTML entities are unescaped, stray backslashes are replaced by spaces and repeated whitespace is collapsed. No lowercasing and no stopword removal is applied.
3. **Remove duplicates.** After cleaning, 87 duplicate texts and 15 texts with conflicting labels were found. All rows of the 15 conflicting texts (30 rows) were dropped, because their true label cannot be known, and the other 72 duplicates were reduced to one copy. This removes 102 rows and leaves 127,498.
4. **Split.** 80 / 10 / 10, stratified by class, with seed 42.

| Split | Articles | Per class |
| --- | --- | --- |
| Train | 101,998 | 25,489 to 25,508 |
| Validation | 12,750 | 3,186 to 3,189 |
| Test | 12,750 | 3,186 to 3,189 |

Duplicates were removed before splitting, so no text appears in more than one split (the overlap between every pair of splits is 0). Articles average 38 words (median 37, 95th percentile 53, maximum 177).

## Rules for using the data

- Every model notebook loads exactly these three files.
- The validation split is used for choosing the learning rate and the best epoch.
- The test split is used once per model, for the final evaluation.
