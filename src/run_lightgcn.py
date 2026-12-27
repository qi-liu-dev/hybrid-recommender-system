import glob
import os
import warnings
from pathlib import Path
from logging import getLogger

import torch
from tqdm import tqdm

import scipy.sparse as sp

# ---------------------------------------------------------------------
# Compatibility patches
# ---------------------------------------------------------------------

# Scipy DOK patch used by the teammate-style working LightGCN script.
def _custom_dok_update(self, d):
    for k, v in d.items():
        self[k] = v

sp.dok_matrix._update = _custom_dok_update
sp.dok_matrix.update = _custom_dok_update

# PyTorch 2.6+ safe loading patch for RecBole checkpoints/cache.
original_torch_load = torch.load

def safe_torch_load(*args, **kwargs):
    if "weights_only" not in kwargs:
        kwargs["weights_only"] = False
    return original_torch_load(*args, **kwargs)

torch.load = safe_torch_load

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.interaction import Interaction
from recbole.model.general_recommender import LightGCN
from recbole.trainer import Trainer
from recbole.utils import init_seed, init_logger

from config import LIGHTGCN_CONFIG, SAVED_DIR, TOPK_CANDIDATES, ensure_dirs
from prepare_recbole import main as prepare_recbole
from data_utils import (
    get_target_users,
    load_context,
    build_user_histories,
    fill_candidates,
    write_candidate_file,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

INFER_BATCH_SIZE = 512

# ---------------------------------------------------------------------
# Fix 1: Force temporal leave-one-out validation for LightGCN
# ---------------------------------------------------------------------
# The previous LightGCN log showed RecBole's default random split:
#   split RS [0.8, 0.1, 0.1], order RO
# This version explicitly removes old eval_setting and uses temporal LS.
TEMPORAL_EVAL_ARGS = {
    "split": {"LS": "valid_and_test"},
    "order": "TO",
    "group_by": "user",
    "mode": "full",
}

# ---------------------------------------------------------------------
# Fix 2: Let LightGCN train longer because validation was still rising
# ---------------------------------------------------------------------
# Previous run peaked at the final epoch around epoch 29/30.
# This version trains for 50 epochs and keeps RecBole's best checkpoint.
LIGHTGCN_EPOCHS = 50
LIGHTGCN_STOPPING_STEP = 10

# Use a separate checkpoint directory so we do not resume old random-split
# LightGCN checkpoints from saved_clean/.
LIGHTGCN_TEMPORAL_SAVED_DIR = Path(SAVED_DIR) / "lightgcn_temporal"


def make_lightgcn_config_dict():
    """Build a LightGCN config dict with explicit temporal validation.

    This function intentionally overrides LIGHTGCN_CONFIG instead of relying
    on config.py, so this file is self-contained and cannot accidentally fall
    back to RecBole's random split default.
    """
    cfg = dict(LIGHTGCN_CONFIG)

    # Remove old/deprecated setting so it cannot override eval_args.
    cfg.pop("eval_setting", None)

    # Force temporal leave-one-out validation.
    cfg["eval_args"] = TEMPORAL_EVAL_ARGS

    # Train longer because the previous LightGCN validation was still rising.
    cfg["epochs"] = LIGHTGCN_EPOCHS
    cfg["stopping_step"] = LIGHTGCN_STOPPING_STEP

    # Use a clean temporal-only checkpoint directory.
    LIGHTGCN_TEMPORAL_SAVED_DIR.mkdir(parents=True, exist_ok=True)
    cfg["checkpoint_dir"] = str(LIGHTGCN_TEMPORAL_SAVED_DIR)

    return cfg


def get_internal_popular_tokens(dataset, k=TOPK_CANDIDATES):
    popular_iids = [
        item for item, _ in dataset.item_counter.most_common(k * 5)
        if item != 0
    ]
    tokens = dataset.id2token(dataset.iid_field, popular_iids).tolist()
    return [str(x) for x in tokens]


def load_best_checkpoint_if_available(model, trainer, config):
    """Load the best RecBole checkpoint into the model after training.

    RecBole saves the best validation checkpoint. Loading it explicitly avoids
    using the final epoch model when validation has already peaked.
    """
    best_model_file = getattr(trainer, "saved_model_file", None)

    if best_model_file and os.path.exists(best_model_file):
        print(f"Loading best LightGCN checkpoint for inference: {best_model_file}")
        checkpoint = torch.load(best_model_file, map_location=config["device"])
        state_dict = checkpoint.get("state_dict", checkpoint)
        model.load_state_dict(state_dict)
        model.to(config["device"])
        model.eval()
    else:
        print("Warning: best checkpoint file not found. Using current LightGCN model state.")

    return model


def train_model(config, train_data, valid_data):
    model = LightGCN(config, train_data.dataset).to(config["device"])
    trainer = Trainer(config, model)

    saved_models = glob.glob(os.path.join(str(LIGHTGCN_TEMPORAL_SAVED_DIR), "LightGCN-*.pth"))
    resume_file = max(saved_models, key=os.path.getctime) if saved_models else None

    if resume_file:
        print(f"Found temporal LightGCN checkpoint. Resuming from: {resume_file}")
        trainer.resume_checkpoint(resume_file)
    else:
        print("No temporal LightGCN checkpoint found. Starting fresh training.")

    print("LightGCN temporal eval_args:", config["eval_args"])
    print("LightGCN epochs:", config["epochs"])

    best_valid_score, best_valid_result = trainer.fit(
        train_data,
        valid_data,
        show_progress=True,
    )

    print("LightGCN best_valid_score:", best_valid_score)
    print("LightGCN best_valid_result:", best_valid_result)

    # Explicitly use the best validation checkpoint for candidate generation.
    model = load_best_checkpoint_if_available(model, trainer, config)
    return model


def generate_candidates(model, config, dataset):
    target_users = get_target_users()
    context = load_context(use_test=True)
    histories_ext = build_user_histories(context)

    uid_map = dataset.field2token_id[dataset.uid_field]
    iid_map = dataset.field2token_id[dataset.iid_field]

    popular_tokens = get_internal_popular_tokens(dataset, TOPK_CANDIDATES)
    records = []
    model.eval()
    k = min(TOPK_CANDIDATES, dataset.item_num - 1)

    batch_users = []
    batch_external_users = []
    batch_seen_internal = []

    def flush_batch():
        if not batch_users:
            return

        uid_tensor = torch.tensor(batch_users, dtype=torch.long, device=config["device"])
        batch = Interaction({config["USER_ID_FIELD"]: uid_tensor})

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

            seen_ext = set(str(x) for x in histories_ext.get(str(external_user), []))
            cands = fill_candidates(tokens, popular_tokens, seen_ext, TOPK_CANDIDATES)

            records.append({
                "user_id": str(external_user),
                "candidates": ",".join(cands),
            })

        batch_users.clear()
        batch_external_users.clear()
        batch_seen_internal.clear()

    for u in tqdm(target_users, desc="LightGCN inference"):
        u = str(u)

        if u not in uid_map:
            seen_ext = set(str(x) for x in histories_ext.get(u, []))
            cands = fill_candidates([], popular_tokens, seen_ext, TOPK_CANDIDATES)
            records.append({
                "user_id": u,
                "candidates": ",".join(cands),
            })
            continue

        seen_ext = set(str(x) for x in histories_ext.get(u, []))
        seen_internal = {iid_map[x] for x in seen_ext if x in iid_map}

        batch_users.append(uid_map[u])
        batch_external_users.append(u)
        batch_seen_internal.append(seen_internal)

        if len(batch_users) >= INFER_BATCH_SIZE:
            flush_batch()

    flush_batch()
    return records


def main():
    print("=== LightGCN pipeline: temporal RecBole config, 50 epochs ===")
    ensure_dirs()
    prepare_recbole()

    lightgcn_config_dict = make_lightgcn_config_dict()

    config = Config(
        model="LightGCN",
        dataset="my_dataset",
        config_dict=lightgcn_config_dict,
    )

    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)
    logger = getLogger()

    print("Creating RecBole dataset...")
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    print("Confirmed RecBole eval_args:", config["eval_args"])

    print("Training LightGCN...")
    model = train_model(config, train_data, valid_data)
    logger.info("LightGCN training complete.")

    print("Generating LightGCN Top-200 candidates...")
    records = generate_candidates(model, config, dataset)
    write_candidate_file("lightgcn_top200.csv", records)


if __name__ == "__main__":
    main()
