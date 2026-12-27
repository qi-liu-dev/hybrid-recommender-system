from data_utils import (
    get_target_users,
    load_context,
    build_user_histories,
    fill_candidates,
    write_candidate_file,
)
from prepare_recbole import main as prepare_recbole
from config import SASREC_CONFIG, SAVED_DIR, TOPK_CANDIDATES, ensure_dirs
from recbole.utils import init_seed, init_logger
from recbole.trainer import Trainer
from recbole.model.sequential_recommender import SASRec
from recbole.data.interaction import Interaction
from recbole.data import create_dataset, data_preparation
from recbole.config import Config
import glob
import os
import warnings
from pathlib import Path
from logging import getLogger

import numpy as np
import torch
from tqdm import tqdm

# PyTorch 2.6+ safe loading patch for RecBole checkpoints/cache.
original_torch_load = torch.load


def safe_torch_load(*args, **kwargs):
    if "weights_only" not in kwargs:
        kwargs["weights_only"] = False
    return original_torch_load(*args, **kwargs)


torch.load = safe_torch_load


warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

INFER_BATCH_SIZE = 512

# ---------------------------------------------------------------------
# Fix 1: Force temporal leave-one-out validation for SASRec as well
# ---------------------------------------------------------------------
# SASRec already appeared to use temporal validation in your latest run,
# but this file makes it explicit and self-contained.
TEMPORAL_EVAL_ARGS = {
    "split": {"LS": "valid_and_test"},
    "order": "TO",
    "group_by": "user",
    "mode": "full",
}

# ---------------------------------------------------------------------
# Fix 2: Reduce maximum SASRec epochs and use the best checkpoint
# ---------------------------------------------------------------------
# Your latest log showed SASRec peaking around epoch 13 and then declining.
# Training for 20 epochs is enough to pass that peak while avoiding unnecessary
# extra training. The best validation checkpoint is explicitly loaded before
# candidate generation, so inference does not use an overfitted final epoch.
SASREC_EPOCHS = 20
SASREC_STOPPING_STEP = 5

# Use a separate checkpoint directory so debug checkpoints and older runs do
# not get mixed into the official SASRec run.
SASREC_TEMPORAL_SAVED_DIR = Path(SAVED_DIR) / "sasrec_temporal"


def make_sasrec_config_dict():
    """Build a SASRec config dict with explicit temporal validation.

    This intentionally overrides config.py values locally so that this file is
    reproducible and cannot accidentally fall back to RecBole's random split
    or resume an old debug checkpoint.
    """
    cfg = dict(SASREC_CONFIG)

    # Remove old/deprecated setting so it cannot override eval_args.
    cfg.pop("eval_setting", None)

    # Force temporal leave-one-out validation.
    cfg["eval_args"] = TEMPORAL_EVAL_ARGS

    # Fewer epochs than the original 30 because validation peaked early.
    cfg["epochs"] = SASREC_EPOCHS
    cfg["stopping_step"] = SASREC_STOPPING_STEP

    # Use a clean official SASRec checkpoint directory.
    SASREC_TEMPORAL_SAVED_DIR.mkdir(parents=True, exist_ok=True)
    cfg["checkpoint_dir"] = str(SASREC_TEMPORAL_SAVED_DIR)

    return cfg


def get_internal_popular_tokens(dataset, k=TOPK_CANDIDATES):
    popular_iids = [
        item for item, _ in dataset.item_counter.most_common(k * 5)
        if item != 0
    ]
    tokens = dataset.id2token(dataset.iid_field, popular_iids).tolist()
    return [str(x) for x in tokens]


def load_best_checkpoint_if_available(model, trainer, config):
    """Load RecBole's best validation checkpoint into the model for inference."""
    best_model_file = getattr(trainer, "saved_model_file", None)

    if best_model_file and os.path.exists(best_model_file):
        print(
            f"Loading best SASRec checkpoint for inference: {best_model_file}")
        checkpoint = torch.load(best_model_file, map_location=config["device"])
        state_dict = checkpoint.get("state_dict", checkpoint)
        model.load_state_dict(state_dict)
        model.to(config["device"])
        model.eval()
    else:
        print("Warning: best checkpoint file not found. Using current SASRec model state.")

    return model


def train_model(config, train_data, valid_data):
    model = SASRec(config, train_data.dataset).to(config["device"])
    trainer = Trainer(config, model)

    saved_models = glob.glob(os.path.join(
        str(SASREC_TEMPORAL_SAVED_DIR), "SASRec-*.pth"))
    resume_file = max(
        saved_models, key=os.path.getctime) if saved_models else None

    if resume_file:
        print(
            f"Found temporal SASRec checkpoint. Resuming from: {resume_file}")
        trainer.resume_checkpoint(resume_file)
    else:
        print("No temporal SASRec checkpoint found. Starting fresh training.")

    print("SASRec temporal eval_args:", config["eval_args"])
    print("SASRec epochs:", config["epochs"])
    print("SASRec stopping_step:", config["stopping_step"])

    best_valid_score, best_valid_result = trainer.fit(
        train_data,
        valid_data,
        show_progress=True,
    )

    print("SASRec best_valid_score:", best_valid_score)
    print("SASRec best_valid_result:", best_valid_result)

    # Explicitly use the best validation checkpoint for candidate generation.
    model = load_best_checkpoint_if_available(model, trainer, config)
    return model


def generate_candidates(model, config, dataset):
    target_users = get_target_users()
    context = load_context(use_test=True)
    train_only_context = load_context(use_test=False)

    histories_ext = build_user_histories(context)
    train_only_histories = build_user_histories(train_only_context)

    uid_map = dataset.field2token_id[dataset.uid_field]
    iid_map = dataset.field2token_id[dataset.iid_field]

    popular_tokens = get_internal_popular_tokens(dataset, TOPK_CANDIDATES)

    records = []
    model.eval()
    max_seq_len = getattr(model, "max_seq_length",
                          SASREC_CONFIG.get("MAX_ITEM_LIST_LENGTH", 50))
    k = min(TOPK_CANDIDATES, dataset.item_num - 1)

    batch_users = []
    batch_external_users = []
    batch_seqs = []
    batch_lens = []
    batch_seen_internal = []

    def flush_batch():
        if not batch_users:
            return

        uid_tensor = torch.tensor(
            batch_users, dtype=torch.long, device=config["device"])
        seq_tensor = torch.tensor(
            np.array(batch_seqs), dtype=torch.long, device=config["device"])
        len_tensor = torch.tensor(
            np.array(batch_lens), dtype=torch.long, device=config["device"])

        batch = Interaction({
            config["USER_ID_FIELD"]: uid_tensor,
            config["ITEM_ID_FIELD"]: torch.zeros_like(uid_tensor),
            model.ITEM_SEQ: seq_tensor,
            model.ITEM_SEQ_LEN: len_tensor,
        })

        with torch.no_grad():
            scores = model.full_sort_predict(batch)
            if scores.dim() == 1:
                scores = scores.view(len(batch_users), dataset.item_num)

            for row_idx, seen_iids in enumerate(batch_seen_internal):
                if seen_iids:
                    scores[row_idx, list(seen_iids)] = -1e9

            # RecBole reserves item id 0 for padding / unknown.
            scores[:, 0] = -1e9

            _, topk_indices = torch.topk(scores, k, dim=-1)

        for row_idx, external_user in enumerate(batch_external_users):
            tokens = dataset.id2token(
                dataset.iid_field,
                topk_indices[row_idx].detach().cpu().numpy(),
            ).tolist()
            tokens = [str(x) for x in tokens]

            seen_ext = set(str(x)
                           for x in histories_ext.get(str(external_user), []))
            cands = fill_candidates(
                tokens, popular_tokens, seen_ext, TOPK_CANDIDATES)

            records.append({
                "user_id": str(external_user),
                "candidates": ",".join(cands),
            })

        batch_users.clear()
        batch_external_users.clear()
        batch_seqs.clear()
        batch_lens.clear()
        batch_seen_internal.clear()

    for u in tqdm(target_users, desc="SASRec inference"):
        u = str(u)

        if u not in uid_map:
            # for cold starters： train-only filter
            seen_ext = set(str(x) for x in train_only_histories.get(u, []))
            cands = fill_candidates(
                [], popular_tokens, seen_ext, TOPK_CANDIDATES)
            records.append({
                "user_id": u,
                "candidates": ",".join(cands),
            })
            continue

        # SASRec input sequence uses train+test context
        hist_ext = [str(x) for x in histories_ext.get(u, [])]
        hist_internal = [iid_map[x] for x in hist_ext if x in iid_map]

        #  But seen mask uses train-only history
        seen_ext = set(str(x) for x in train_only_histories.get(u, []))
        seen_internal = {iid_map[x] for x in seen_ext if x in iid_map}

        seq = hist_internal[-max_seq_len:]
        seq_len = len(seq)

        pad_seq = np.zeros(max_seq_len, dtype=np.int64)
        if seq_len > 0:
            pad_seq[:seq_len] = seq

        final_len = max(1, seq_len)

        batch_users.append(uid_map[u])
        batch_external_users.append(u)
        batch_seqs.append(pad_seq)
        batch_lens.append(final_len)
        batch_seen_internal.append(seen_internal)

        if len(batch_users) >= INFER_BATCH_SIZE:
            flush_batch()

    flush_batch()
    return records


def main():
    print("=== SASRec pipeline: temporal RecBole config, 20 epochs, best checkpoint ===")
    ensure_dirs()
    prepare_recbole()

    sasrec_config_dict = make_sasrec_config_dict()

    config = Config(
        model="SASRec",
        dataset="my_dataset",
        config_dict=sasrec_config_dict,
    )

    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)
    logger = getLogger()

    print("Creating RecBole dataset...")
    dataset = create_dataset(config)
    train_data, valid_data, _ = data_preparation(config, dataset)

    print("Confirmed RecBole eval_args:", config["eval_args"])

    print("Training SASRec...")
    model = train_model(config, train_data, valid_data)
    logger.info("SASRec training complete.")

    print("Generating SASRec Top-200 candidates...")
    records = generate_candidates(model, config, dataset)
    write_candidate_file("sasrec_top200.csv", records)


if __name__ == "__main__":
    main()
