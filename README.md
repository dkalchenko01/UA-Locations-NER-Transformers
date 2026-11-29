# UA-Locations-NER-Transformers

## Data insights

**Notebook:** `01_eda.ipynb`

- Training data: 1.01M Ukrainian and 8.03M russian texts. Only 23% / 31% contain locations.
- Test: 477 posts, roughly 90% Ukrainian (character-based estimate). Median length is 264 characters, compared to 91–110 in training. **85%** texts have line breaks and **52%** match the emoji pattern.
- Ukrainian training texts have maximum **255 characters**, while test reaches 3,682. Models must handle longer posts and unfamiliar symbols; sentence-validation scores may overestimate test performance.
- Labels use character spans `[start, end)`. Some names have incorrect boundaries or irrelevant labels (despite the valid offsets).

## Validation

**Notebooks:** `02_validation.ipynb`, `02b_adversarial_validation.ipynb`

We reused the fixed validation strategy from Assignment 3. Near-duplicate Ukrainian texts stay in one split; russian sentences are grouped by `doc_id`.

- GroupShuffleSplit, seed 17, Ukrainian 80/10/10.
- Removed duplicates and conflicting annotations.
- Subsampled russian training data to reflect the test language mix.

| Source | Train | Validation | Holdout |
|---|---:|---:|---:|
| Ukrainian | 805,983 | 100,741 | 100,757 |
| russian | 100,000 | 24,626 | 24,743 |

- Adversarial validation from Assignment 3 confirmed a strong train-test distribution shift (ROC AUC ≈ 0.95).
- The 26-post `labeling_sample.csv` is closer to the test distribution (ROC AUC = 0.602 for sample vs. test). We use it as an additional diagnostic, despite incomplete annotations.
- Main metric: **official normalized micro F1**. Additional metrics: precision, recall, exact entity-level F1 and mean per-text F1.

## Data quality and reannotation

**Notebooks:** `06_loc_quality.ipynb`, `07_reannotations.ipynb`

We identified missing locations, incorrect boundaries and irrelevant labels in the original annotations.

- Compared different reannotation strategies and selected the best-performing one (clean_reannotation)
- Reannotated 1,156,850 Ukrainian and russian texts using GPT-4.1-mini via Azure OpenAI
- Manually resolved the remaining annotation errors
- Preserved the original texts, row IDs and train, validation and holdout splits

## mDeBERTa-v3-base

**Notebook:** `04_mdeberta_v3_base_clean.ipynb`

- Fine-tuned the last 8 encoder layers on 100k reannotated texts (80k Ukrainian, 20k russian).
- Last hidden state with a linear classification head, cross-entropy loss, AdamW and linear learning rate scheduling over 3 epochs.
- Optimized BIO decoding, entity merging, post-processing and confidence thresholds on a 5k validation subset, followed by threshold tuning on the manually labeled sample (labeling_sample).
- Best Kaggle public F1: **0.64674** (Viterbi decoding, v4_combined post-processing, mean confidence, threshold 0.97).
