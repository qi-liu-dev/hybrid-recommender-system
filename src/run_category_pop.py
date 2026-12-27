from __future__ import annotations

from collections import defaultdict, Counter
import numpy as np
import pandas as pd
from tqdm import tqdm

from config import ITEM_META_PATH, TOPK_CANDIDATES, ensure_dirs
from data_utils import (
    get_target_users,
    load_context,
    build_user_histories,
    fill_candidates,
    write_candidate_file,
)


def main() -> None:
    print("=== Category-Aware Popularity Candidate Generator (Strict Train-Only Edition) ===")
    ensure_dirs()

    # load Metadata
    print("Loading item metadata...")
    if not ITEM_META_PATH.exists():
        raise FileNotFoundError(f"Missing item_meta.csv at {ITEM_META_PATH}")

    meta = pd.read_csv(ITEM_META_PATH)
    meta["item_id"] = meta["item_id"].astype(str)

    # Fill in missing values for ratings and review counts
    meta["average_rating"] = pd.to_numeric(
        meta["average_rating"], errors="coerce").fillna(0.0)
    meta["rating_number"] = pd.to_numeric(
        meta["rating_number"], errors="coerce").fillna(0.0)

    # Create a mapping dictionary linking items to main categories, ratings, and the number of reviews
    item2cat = {}
    item2rating = dict(zip(meta["item_id"], meta["average_rating"]))
    item2votes = dict(zip(meta["item_id"], meta["rating_number"]))

    if "main_category" in meta.columns:
        item2cat = dict(zip(meta["item_id"], meta["main_category"]))
    else:
        print("Warning: 'main_category' not found in item_meta.csv. Falling back to global pop.")

    # load Train data
    print("Loading ONLY train context...")
    train_context = load_context(use_test=False)
    if train_context.empty or "timestamp" not in train_context.columns:
        raise ValueError("Train context is empty or missing timestamp.")

    #  Calculate the time-decay popularity score based on the training data
    print("Computing time-decayed category popularity...")
    now = float(train_context["timestamp"].max())
    delta = np.maximum(
        now - train_context["timestamp"].to_numpy(dtype=float), 0.0)

    scale = 86400000.0 if now > 10**11 else 86400.0
    days = delta / scale
    weights = np.power(0.5, days / 180.0)  # 180 days decay

    train_context["weight"] = weights
    train_context["category"] = train_context["item_id"].astype(
        str).map(item2cat).fillna("Unknown")

    cat_item_scores = defaultdict(lambda: defaultdict(float))
    global_scores = defaultdict(float)

    for row in train_context.itertuples(index=False):
        cat = getattr(row, "category")
        item = str(getattr(row, "item_id"))
        w = float(getattr(row, "weight"))

        cat_item_scores[cat][item] += w
        global_scores[item] += w

    # Sort products in each major category by multiple criteria: engagement score (priority) -> number of reviews -> overall rating
    cat_pop_dict = {}
    for cat, item_scores in cat_item_scores.items():
        sorted_items = [
            item for item, _ in sorted(
                item_scores.items(),
                key=lambda x: (x[1], item2votes.get(
                    x[0], 0.0), item2rating.get(x[0], 0.0)),
                reverse=True
            )
        ]
        cat_pop_dict[cat] = sorted_items[:TOPK_CANDIDATES]

    # Global trending content now also incorporates metadata quality metrics for multi-level fallback ranking
    global_pop = [
        item for item, _ in sorted(
            global_scores.items(),
            key=lambda x: (x[1], item2votes.get(x[0], 0.0),
                           item2rating.get(x[0], 0.0)),
            reverse=True
        )
    ][:TOPK_CANDIDATES]

    # Building User Profiles (Entirely Based on Train)
    print("Building user histories strictly from Train...")
    histories = build_user_histories(train_context)  # no test data

    records = []

    target_users = [str(u) for u in get_target_users()]

    print("Generating predictions for target users...")
    for u in tqdm(target_users, desc="Strict Pop inference"):
        # If the target user has a history in the training dataset, retrieve it; if not (cold start), return an empty list.
        hist = [str(x) for x in histories.get(u, [])]
        seen = set(hist)

        # Identify the top-level categories with the highest user engagement in the [training set]繁的大类目
        user_cats = [item2cat.get(item, "Unknown") for item in hist]
        if user_cats:
            most_common_cat = Counter(user_cats).most_common(1)[0][0]
            # Retrieve high-quality, popular products in this category that are ranked using a combination of metadata
            fallback = cat_pop_dict.get(most_common_cat, global_pop)
        else:
            # For users who are completely new to the platform (who have never appeared in the train), directly show them the most popular products with the highest overall quality.
            fallback = global_pop

        # Filter out the items he has viewed in the “train” set, and use the global top items to bring the total number of candidates up to 200.
        cands = fill_candidates(fallback, global_pop, seen, TOPK_CANDIDATES)

        records.append({
            "user_id": u,
            "candidates": ",".join(cands),
        })

    write_candidate_file("category_pop_top200.csv", records)
    print("Successfully Done! Strict train-only predictions saved to category_pop_top200.csv")


if __name__ == "__main__":
    main()
