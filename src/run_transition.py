from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import TRAIN_PATH, TEST_PATH, TOPK_CANDIDATES, ensure_dirs
from data_utils import (
    get_target_users,
    load_context,
    build_user_histories,
    fill_candidates,
    write_candidate_file,
)


# Build transition statistics from train.csv only.
# This keeps model construction separate from test.csv.
BUILD_TRANSITIONS_FROM_TEST = False

# Use train+test as user context for inference.
USE_TEST_AS_CONTEXT = True

# Mask only train.csv seen items, so test.csv items are not automatically blocked.
MASK_TRAIN_ONLY = True


# Hyperparameters
NEXT_WINDOW = 5              # count item transitions within next 5 steps
MAX_HISTORY_FOR_PRED = 5    # use last 5 user items for scoring
HISTORY_DECAY = 0.75         # most recent item matters most
DISTANCE_DECAY = 0.70        # immediate next item matters most
N_NEIGHBORS = 500            # keep top transition targets per item
POPULARITY_PENALTY = 0.35    # reduce dominance of very popular items
TOP_FALLBACK_POP = 1000


def read_interactions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[["user_id", "item_id", "timestamp"]].copy()

    df["user_id"] = df["user_id"].astype(str)
    df["item_id"] = df["item_id"].astype(str)
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce").fillna(0)

    df = df.dropna(subset=["user_id", "item_id"])
    df = df.sort_values(["user_id", "timestamp"])

    return df


def build_sequences(df: pd.DataFrame) -> Dict[str, List[str]]:
    seqs: Dict[str, List[str]] = {}
    for u, g in df.groupby("user_id", sort=False):
        seqs[str(u)] = [str(x) for x in g["item_id"].tolist()]
    return seqs


def dedup_recent(seq: Sequence[str], max_len: int) -> List[str]:
    """Return most-recent-first unique items."""
    out: List[str] = []
    seen: Set[str] = set()

    for x in reversed(seq):
        x = str(x)
        if x not in seen:
            out.append(x)
            seen.add(x)

        if len(out) >= max_len:
            break

    return out


def recent_popularity(df: pd.DataFrame, k: int = TOP_FALLBACK_POP) -> List[str]:
    """Time-aware fallback popularity."""
    if df.empty:
        return []

    df = df.copy()
    df["item_id"] = df["item_id"].astype(str)
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce").fillna(0)

    now = float(df["timestamp"].max())
    delta = np.maximum(now - df["timestamp"].to_numpy(dtype=float), 0.0)

    # timestamps appear to be milliseconds
    scale = 86400000.0 if now > 10**11 else 86400.0
    days = delta / scale

    # Half-life roughly one year
    weights = np.power(0.5, days / 365.0)

    pop = defaultdict(float)
    for item, w in zip(df["item_id"].tolist(), weights):
        pop[item] += float(w)

    return [item for item, _ in sorted(pop.items(), key=lambda x: x[1], reverse=True)[:k]]


def build_transition_neighbors(seqs: Dict[str, List[str]]) -> Dict[str, List[Tuple[str, float]]]:
    """Build item_i -> item_j transition candidates."""
    trans = defaultdict(Counter)
    item_freq = Counter()

    for seq in tqdm(seqs.values(), desc="Building transition counts"):
        seq = [str(x) for x in seq]
        n = len(seq)

        for item in seq:
            item_freq[item] += 1

        for i in range(n):
            src = seq[i]

            for offset in range(1, NEXT_WINDOW + 1):
                j = i + offset
                if j >= n:
                    break

                dst = seq[j]
                if src == dst:
                    continue

                # Closer next items get larger weight.
                w = DISTANCE_DECAY ** (offset - 1)
                trans[src][dst] += w

    neighbors: Dict[str, List[Tuple[str, float]]] = {}

    for src, counter in tqdm(trans.items(), desc="Normalizing transition scores"):
        scored: List[Tuple[str, float]] = []

        for dst, c in counter.items():
            dst_freq = max(item_freq[dst], 1)

            # Penalize very popular destination items a bit.
            score = float(c) / (dst_freq ** POPULARITY_PENALTY)

            if score > 0:
                scored.append((dst, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        neighbors[src] = scored[:N_NEIGHBORS]

    return neighbors


def score_user(
    history: Sequence[str],
    neighbors: Dict[str, List[Tuple[str, float]]],
    seen: Set[str],
    fallback: Sequence[str],
    k: int = TOPK_CANDIDATES,
) -> List[str]:
    recent_items = dedup_recent(history, MAX_HISTORY_FOR_PRED)

    scores = defaultdict(float)

    for pos, src in enumerate(recent_items):
        hist_w = HISTORY_DECAY ** pos

        for dst, trans_score in neighbors.get(src, []):
            if dst in seen:
                continue

            scores[dst] += hist_w * trans_score

    ranked = [item for item, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]

    return fill_candidates(ranked, list(fallback), seen, k)


def main() -> None:
    print("=== Transition / Markov candidate generator ===")
    print("BUILD_TRANSITIONS_FROM_TEST:", BUILD_TRANSITIONS_FROM_TEST)
    print("USE_TEST_AS_CONTEXT:", USE_TEST_AS_CONTEXT)
    print("MASK_TRAIN_ONLY:", MASK_TRAIN_ONLY)

    ensure_dirs()

    train = read_interactions(TRAIN_PATH)

    if BUILD_TRANSITIONS_FROM_TEST:
        test = read_interactions(TEST_PATH)
        transition_df = pd.concat([train, test], ignore_index=True)
        print("Building transitions from train + test")
    else:
        transition_df = train
        print("Building transitions from train only")

    seqs = build_sequences(transition_df)
    neighbors = build_transition_neighbors(seqs)

    # Inference history: train + test
    history_context = load_context(use_test=USE_TEST_AS_CONTEXT)
    histories = build_user_histories(history_context)

    # Seen mask: train only
    if MASK_TRAIN_ONLY:
        seen_context = load_context(use_test=False)
    else:
        seen_context = history_context

    seen_histories = build_user_histories(seen_context)

    fallback = recent_popularity(history_context, TOP_FALLBACK_POP)

    records = []
    target_users = [str(u) for u in get_target_users()]

    for u in tqdm(target_users, desc="Transition inference"):
        hist = [str(x) for x in histories.get(u, [])]
        seen = set(str(x) for x in seen_histories.get(u, []))

        cands = score_user(hist, neighbors, seen, fallback, TOPK_CANDIDATES)

        records.append({
            "user_id": u,
            "candidates": ",".join(cands),
        })

    write_candidate_file("transition_top200.csv", records)
    print("Wrote candidates/transition_top200.csv")


if __name__ == "__main__":
    main()
