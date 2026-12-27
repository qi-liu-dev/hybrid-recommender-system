"""
Generate ItemKNN / co-visitation candidates for the RecSys challenge.

Default behavior:
- Build item-item similarity from train.csv only.
- Use train.csv + test.csv as inference context/history when USE_TEST_AS_CONTEXT=True.
- Write candidates/itemknn_top200.csv with columns: user_id,candidates

Run from project root:
    python src/run_itemknn.py
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import math
import numpy as np
import pandas as pd
from tqdm import tqdm
import argparse

from config import TRAIN_PATH, TEST_PATH, TOPK_CANDIDATES, ensure_dirs
from data_utils import (
    get_target_users,
    load_context,
    build_user_histories,
    fill_candidates,
    write_candidate_file,
)

# ---------------------------------------------------------------------
# Main switches
# ---------------------------------------------------------------------

# Use train.csv + test.csv as observed inference context/history.
USE_TEST_AS_CONTEXT = True

# Safer default: learn item-item similarity from train.csv only.
# If you explicitly want to build co-visitation from train+test as well,
# set this to True, but note that this is stronger use of test.csv.
USE_TEST_FOR_SIMILARITY = False

# ---------------------------------------------------------------------
# ItemKNN hyperparameters
# ---------------------------------------------------------------------

# max recent items per user for building co-visitation
MAX_USER_ITEMS_FOR_SIM = 60
# max recent history items used for scoring a target user
MAX_HISTORY_FOR_PRED = 60
N_NEIGHBORS = 500                 # keep top neighbors per source item
RECENCY_DECAY = 0.88              # scoring decay for older user-history items
DISTANCE_DECAY = 0.75             # co-visitation decay by sequence distance
POPULARITY_PENALTY = 0.35         # penalize extremely popular destination items
TOP_FALLBACK_POP = 1000           # fallback candidate pool size


def read_interactions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"user_id", "item_id", "timestamp"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    df = df[["user_id", "item_id", "timestamp"]].copy()
    df["user_id"] = df["user_id"].astype(str)
    df["item_id"] = df["item_id"].astype(str)
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce").fillna(0)
    df = df.dropna(subset=["user_id", "item_id"])
    return df


def build_sequences(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Return user -> time-sorted item sequence, keeping repeated events."""
    df = df.sort_values(["user_id", "timestamp"])
    seqs: Dict[str, List[str]] = {}
    for u, g in df.groupby("user_id", sort=False):
        seqs[str(u)] = [str(x) for x in g["item_id"].tolist()]
    return seqs


def dedup_keep_order_reversed(items: Sequence[str]) -> List[str]:
    """Deduplicate a sequence while preserving most-recent-first order."""
    out: List[str] = []
    seen: Set[str] = set()
    for x in reversed(items):
        x = str(x)
        if x not in seen:
            out.append(x)
            seen.add(x)
    return out


def recent_popularity(df: pd.DataFrame, k: int = TOP_FALLBACK_POP) -> List[str]:
    """Time-aware fallback popularity."""
    if df.empty:
        return []

    now = float(df["timestamp"].max())
    delta = np.maximum(now - df["timestamp"].to_numpy(dtype=float), 0.0)
    scale = 86400.0 if now < 10**11 else 86400000.0
    days = delta / scale
    weights = np.power(0.5, days / 365.0)

    pop = defaultdict(float)
    for item, w in zip(df["item_id"].astype(str).tolist(), weights):
        pop[item] += float(w)

    return [item for item, _ in sorted(pop.items(), key=lambda kv: kv[1], reverse=True)[:k]]


def build_itemknn(seqs: Dict[str, List[str]], DISTANCE_DECAY: float = DISTANCE_DECAY, POPULARITY_PENALTY: float = POPULARITY_PENALTY) -> Dict[str, List[Tuple[str, float]]]:
    """Build directional + weak symmetric item co-visitation neighbors."""
    item_freq = Counter()
    cooc: Dict[str, Counter] = defaultdict(Counter)

    for seq in tqdm(seqs.values(), desc="Building ItemKNN co-visitation"):
        recent_unique = dedup_keep_order_reversed(seq)[:MAX_USER_ITEMS_FOR_SIM]
        if not recent_unique:
            continue

        for item in recent_unique:
            item_freq[item] += 1

        n = len(recent_unique)
        for i, src in enumerate(recent_unique):
            max_j = min(n, i + 30)
            for j in range(i + 1, max_j):
                dst = recent_unique[j]
                if src == dst:
                    continue

                dist = j - i
                w = DISTANCE_DECAY ** (dist - 1)

                cooc[src][dst] += w
                cooc[dst][src] += 0.5 * w

    neighbors: Dict[str, List[Tuple[str, float]]] = {}
    for src, counter in tqdm(cooc.items(), desc="Normalizing/pruning ItemKNN"):
        src_freq = max(item_freq[src], 1)
        scored = []

        for dst, c in counter.items():
            dst_freq = max(item_freq[dst], 1)
            sim = c / math.sqrt(src_freq * dst_freq)
            sim = sim / (dst_freq ** POPULARITY_PENALTY)
            if sim > 0:
                scored.append((dst, float(sim)))

        scored.sort(key=lambda x: x[1], reverse=True)
        neighbors[src] = scored[:N_NEIGHBORS]

    return neighbors


def score_user(
    history: Sequence[str],
    neighbors: Dict[str, List[Tuple[str, float]]],
    seen: Set[str],
    fallback: Sequence[str],
    k: int = TOPK_CANDIDATES,
    RECENCY_DECAY: float = RECENCY_DECAY,
) -> List[str]:
    """Score candidates for one user from recent history and item neighbors."""
    recent_items = dedup_keep_order_reversed(history)[:MAX_HISTORY_FOR_PRED]
    scores = defaultdict(float)

    for pos, src in enumerate(recent_items):
        hist_w = RECENCY_DECAY ** pos
        for dst, sim in neighbors.get(src, []):
            if dst in seen:
                continue
            scores[dst] += hist_w * sim

    ranked = [item for item, _ in sorted(
        scores.items(), key=lambda kv: kv[1], reverse=True)]
    return fill_candidates(ranked, list(fallback), seen, k)


def main(filename: str, RECENCY_DECAY: float = RECENCY_DECAY, DISTANCE_DECAY: float = DISTANCE_DECAY, POPULARITY_PENALTY: float = POPULARITY_PENALTY) -> None:
    print("=== ItemKNN candidate generation ===")
    print(f"USE_TEST_AS_CONTEXT     = {USE_TEST_AS_CONTEXT}")
    print(f"USE_TEST_FOR_SIMILARITY = {USE_TEST_FOR_SIMILARITY}")
    ensure_dirs()

    train = read_interactions(TRAIN_PATH)

    if USE_TEST_FOR_SIMILARITY:
        if not TEST_PATH.exists():
            raise FileNotFoundError(f"TEST_PATH not found: {TEST_PATH}")
        sim_df = pd.concat(
            [train, read_interactions(TEST_PATH)], ignore_index=True)
        print("Building ItemKNN similarity from train.csv + test.csv")
    else:
        sim_df = train
        print("Building ItemKNN similarity from train.csv only")

    sim_seqs = build_sequences(sim_df)
    neighbors = build_itemknn(sim_seqs, DISTANCE_DECAY, POPULARITY_PENALTY)

    context = load_context(use_test=USE_TEST_AS_CONTEXT)
    histories = build_user_histories(context)
    fallback = recent_popularity(context, TOP_FALLBACK_POP)

    target_users = [str(u) for u in get_target_users()]
    records = []

    for u in tqdm(target_users, desc="ItemKNN inference"):
        hist = [str(x) for x in histories.get(u, [])]
        seen = set(hist)
        cands = score_user(hist, neighbors, seen, fallback,
                           TOPK_CANDIDATES, RECENCY_DECAY)
        records.append({"user_id": u, "candidates": ",".join(cands)})

    write_candidate_file(filename, records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recency", type=float, default=0.88)
    parser.add_argument("--distance", type=float, default=0.75)
    parser.add_argument("--pop", type=float, default=0.35)
    parser.add_argument("--filename", type=str, default="itemknn_top200.csv")
    args = parser.parse_args()

    main(filename=args.filename, RECENCY_DECAY=args.recency, DISTANCE_DECAY=args.distance,
         POPULARITY_PENALTY=args.pop)
