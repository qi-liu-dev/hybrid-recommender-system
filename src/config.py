from pathlib import Path
import torch

# Robust project root: this file is in src/, so parent is project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RECBOL_DATA_DIR = PROJECT_ROOT / "recbole_data"
CANDIDATE_DIR = PROJECT_ROOT / "candidates"
SUBMISSION_DIR = PROJECT_ROOT / "submissions"
SAVED_DIR = PROJECT_ROOT / "saved_clean"
LOG_DIR = PROJECT_ROOT / "logs"

RANDOM_SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TOPK_CANDIDATES = 200
FINAL_TOPK = 10

# The exact requested hybrid weights.
FUSION_WEIGHTS = {
    "sasrec":     0.30,
    "lightgcn":   0.20,
    "itemknn":    0.25,
    "transition": 0.15,
    "recent_pop": 0.10,
}

REQUIRED_CANDIDATES = {
    "sasrec":     "sasrec_top200.csv",
    "lightgcn":   "lightgcn_top200.csv",
    "itemknn":    "itemknn_top200.csv",
    "transition": "transition_top200.csv",
    "recent_pop": "recent_pop_top200.csv",
}


def data_path(filename: str) -> Path:
    """Resolve data file from data/ first, then project root for backward compatibility."""
    p1 = DATA_DIR / filename
    p2 = PROJECT_ROOT / filename
    if p1.exists():
        return p1
    if p2.exists():
        return p2
    return p1


TRAIN_PATH = data_path("train.csv")
TEST_PATH = data_path("test.csv")
ITEM_META_PATH = data_path("item_meta.csv")
SAMPLE_SUBMISSION_PATH = data_path("sample_submission.csv")


def ensure_dirs() -> None:
    for d in [DATA_DIR, RECBOL_DATA_DIR, CANDIDATE_DIR, SUBMISSION_DIR, SAVED_DIR, LOG_DIR]:
        d.mkdir(parents=True, exist_ok=True)


# Teammate-style RecBole configuration.
# This is intentionally close to the notebook style that worked in Colab.
COMMON_REC_CONFIG = {
    "data_path": str(RECBOL_DATA_DIR) + "/",
    "dataset": "my_dataset",
    "USER_ID_FIELD": "user_id",
    "ITEM_ID_FIELD": "item_id",
    "TIME_FIELD": "timestamp",
    "load_col": {"inter": ["user_id", "item_id", "timestamp"]},
    "rm_dataset_cache": True,
    "eval_setting": "TO_LS,full",
    "metrics": ["Recall", "NDCG"],
    "topk": [10],
    "valid_metric": "Recall@10",
    "eval_batch_size": 4096,
    "device": DEVICE,
    "seed": RANDOM_SEED,
    "checkpoint_dir": str(SAVED_DIR),
    # Never use RecBole's default truncation filter
    "user_inter_num_interval": "[1,inf)",
    "item_inter_num_interval": "[1,inf)",
    "val_interval": None,
}

SASREC_CONFIG = {
    **COMMON_REC_CONFIG,
    "MAX_ITEM_LIST_LENGTH": 20,
    "train_batch_size": 256,
    "epochs": 30,
    "learning_rate": 0.005,
    "hidden_size": 32,
    "num_blocks": 1,
    "num_heads": 1,
    "dropout_prob": 0.5,
    "train_neg_sample_args": None,
    "loss_type": "CE",
}

LIGHTGCN_CONFIG = {
    **COMMON_REC_CONFIG,
    "train_batch_size": 1024,
    "epochs": 30,
    "learning_rate": 0.001,
    "embedding_size": 64,
    "n_layers": 2,
}
