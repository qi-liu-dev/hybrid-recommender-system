# Recommender Systems Final Project

## Overview

This repository contains the code for the final recommender-system Kaggle project. The system builds a hybrid top-10 recommender from several complementary candidate generators:

- **Recent popularity**: time-decayed popularity baseline used as a strong fallback.
- **ItemKNN**: item-item co-visitation recommender with recency, distance, and popularity-penalty weighting.
- **Transition / Markov model**: next-item transition candidates from short sequential windows.
- **SASRec**: Transformer-based sequential recommender trained with RecBole.
- **LightGCN**: graph-based collaborative filtering model trained with RecBole.
- **RRF fusion**: weighted reciprocal-rank fusion to combine the candidate sources.

The final Kaggle submission used the following local output file.

```text
submissions/fusion_K85_sasrec_h64_lr0p0002.csv
```

It achieved a Kaggle public score of **0.01883**.

## Directory structure

The repository contains source code, a Colab notebook and aggregate experiment results. Keep input data, model checkpoints, logs, candidate rankings and per-user predictions local.

```text
.
├── README.md
├── notebook/
│   └── rsfinal.ipynb
├── requirements.txt
├── src/
│   ├── config.py
│   ├── validate.py
│   ├── prepare_recbole.py
│   ├── data_utils.py
│   ├── run_recent_pop.py
│   ├── run_itemknn.py
│   ├── run_transition.py
│   ├── run_sasrec.py
│   ├── run_lightgcn.py
│   ├── fusion.py
│   ├── fusion_sasrec_variant_K85.py
│   ├── check_submission.py
│   └── ...
└── figures/
    ├── sasrec_hyperparameter_heatmap.png
    └── sasrec_hyperparameter_tuning_results.csv
```

## Running the notebook in Google Colab

The main notebook is:

```text
notebook/rsfinal.ipynb
```

To run it in Google Colab, first upload or unzip the whole project folder to Google Drive with the following structure:

```text
MyDrive/
└── rsfinal/
    ├── README.md
    ├── requirements.txt
    ├── data/
    │   ├── train.csv
    │   ├── test.csv
    │   ├── item_meta.csv
    │   └── sample_submission.csv
    ├── src/
    ├── notebook/
    │   └── rsfinal.ipynb
    ├── candidates/
    ├── submissions/
    └── figures/
```

Then open `notebook/rsfinal.ipynb` in Google Colab. The notebook assumes that the project root is located at:

```text
/content/drive/MyDrive/rsfinal
```

At the beginning of the notebook, mount Google Drive and change into the project directory:

```python
from google.colab import drive
drive.mount("/content/drive")

%cd /content/drive/MyDrive/rsfinal
```

If your project folder has a different name or location, update all `%cd` and shell `cd` paths accordingly before running the rest of the notebook.

The notebook is organized in the following order:

1. Environment setup and optional dependency repair.
2. Data validation and RecBole preprocessing.
3. Candidate generation for recent popularity, ItemKNN, transition, SASRec, and LightGCN.
4. Weighted RRF fusion and fusion-weight tuning.
5. Ablation experiments.
6. SASRec hyperparameter tuning.

## Data

Create a local `data/` directory and place the four competition files in it before running the notebook.

```text
data/train.csv
data/test.csv
data/item_meta.csv
data/sample_submission.csv
```

## Final model configuration

The final selected ensemble uses weighted reciprocal-rank fusion with:

```text
RRF_K = 85

itemknn:     0.25
sasrec:      0.25
recent_pop:  0.45
transition:  0.025
lightgcn:    0.025
```

The selected SASRec hyperparameter setting is:

```text
hidden_size = 64
learning_rate = 0.0002
MAX_ITEM_LIST_LENGTH = 20
num_blocks = 1
num_heads = 1
dropout_prob = 0.5
```

`run_sasrec.py` forces temporal leave-one-out validation, trains for up to 20 epochs, uses early stopping, and explicitly reloads the best validation checkpoint before inference.

## Fast reproduction from saved candidate files

After generating the five candidate lists locally, keep them in `candidates/`. To rerun the selected fusion step with the tuned SASRec candidates, run the following commands from the project root.

```bash
python src/fusion_sasrec_variant_K85.py \
  --sasrec-file sasrec_h64_lr0p0002_top200.csv \
  --output final_submission.csv

python src/check_submission.py
```

This writes:

```text
submissions/final_submission.csv
```

## Main scripts

### `src/validate.py`

Checks the input data files and prints dataset statistics, including number of users, items, interactions, and average interactions per user.

### `src/prepare_recbole.py`

Converts `train.csv` into RecBole `.inter` format. It uses the training interactions only.

### `src/run_recent_pop.py`

Builds a time-decayed recent-popularity candidate list. It is an important fallback because the dataset is sparse and recent global item demand is strong.

### `src/run_itemknn.py`

Builds an item-item co-visitation recommender. Important hyperparameters include:

```text
MAX_USER_ITEMS_FOR_SIM = 60
MAX_HISTORY_FOR_PRED = 60
N_NEIGHBORS = 500
RECENCY_DECAY = 0.88
DISTANCE_DECAY = 0.75
POPULARITY_PENALTY = 0.35
```

By default, item-item similarity is built from `train.csv`; the test file can be used only as inference context.

### `src/run_transition.py`

Builds a Markov-style transition recommender using short next-item windows. It contributes a small complementary sequential signal.

### `src/run_sasrec.py`

Trains SASRec with RecBole using temporal leave-one-out validation and writes:

```text
candidates/sasrec_top200.csv
```

### `src/run_lightgcn.py`

Trains LightGCN with RecBole and writes:

```text
candidates/lightgcn_top200.csv
```

### `src/fusion.py`

Combines the five main candidate sources with weighted reciprocal-rank fusion and writes:

```text
submissions/final_submission.csv
```

### `src/fusion_sasrec_variant_K85.py`

Utility script used for SASRec hyperparameter analysis. It keeps the final RRF_K and fusion weights fixed and replaces only the SASRec candidate file.

## Hyperparameter analysis

The main tuning was done at two levels:

1. **Fusion-level tuning**
   - RRF_K values were tested in the range 40 to 100.
   - The best selected fusion setting used `RRF_K=85`.
   - The final fusion weights were:
     - itemknn: 0.25
     - sasrec: 0.25
     - recent_pop: 0.45
     - transition: 0.025
     - lightgcn: 0.025

2. **SASRec tuning**
   - Learning rate and hidden size were tuned under the fixed `RRF_K=85` ensemble.
   - The tried grid was:

```text
hidden_size ∈ {32, 64, 128}
learning_rate ∈ {0.001, 0.0005, 0.0002}
```

The best setting was:

```text
hidden_size = 64
learning_rate = 0.0002
public_score = 0.01883
```

The heatmap and tuning table are stored in:

```text
figures/sasrec_hyperparameter_heatmap.png
figures/sasrec_hyperparameter_tuning_results.csv
```

## Additional experiments

Several additional fusion and metadata experiments were tested:

- Higher recent-popularity weights.
- Different RRF_K values.
- ItemKNN decay and popularity-penalty variants.
- Category-aware popularity.
- Metadata semantic clustering / TIGER-lite.

The metadata/TIGER-lite source did not improve the public score. Therefore, it is treated as an ablation experiment and is not included in the final selected ensemble.

## Validation

To validate a generated submission, run:

```bash
python src/check_submission.py
```

It checks:

- row count matches `sample_submission.csv`;
- `ID` and `user_id` order match the sample file;
- every row contains exactly 10 recommendations;
- no duplicate items appear within a user’s top-10 list;
- recommended items are known from the provided data.
