from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set

import pandas as pd

from config import (
    TRAIN_PATH, TEST_PATH, ITEM_META_PATH, SAMPLE_SUBMISSION_PATH,
    TOPK_CANDIDATES, CANDIDATE_DIR
)

def load_train() -> pd.DataFrame:
    return pd.read_csv(TRAIN_PATH)

def load_test() -> pd.DataFrame:
    if TEST_PATH.exists():
        return pd.read_csv(TEST_PATH)
    return pd.DataFrame(columns=["user_id", "item_id", "timestamp"])

def load_item_meta() -> pd.DataFrame:
    if ITEM_META_PATH.exists():
        return pd.read_csv(ITEM_META_PATH)
    return pd.DataFrame(columns=["item_id", "main_category"])

def load_sample_submission() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_SUBMISSION_PATH)

def normalize_interactions(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "user_id" in out.columns:
        out["user_id"] = out["user_id"].astype(str)
    if "item_id" in out.columns:
        out["item_id"] = out["item_id"].astype(str)
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_numeric(out["timestamp"], errors="coerce")
    return out

def load_context(use_test: bool = True) -> pd.DataFrame:
    """Interaction context for inference history and seen-item filtering.

    Training models should use train.csv only.
    For inference, using test.csv as context is allowed only if it contains observed history rows.
    """
    train = normalize_interactions(load_train())
    frames = [train]
    if use_test and TEST_PATH.exists():
        test = normalize_interactions(load_test())
        if {"user_id", "item_id"}.issubset(test.columns):
            frames.append(test)
    ctx = pd.concat(frames, ignore_index=True)
    if "timestamp" in ctx.columns:
        ctx = ctx.dropna(subset=["timestamp"]).sort_values(["user_id", "timestamp"])
    return ctx

def get_target_users() -> List[str]:
    sample = load_sample_submission()
    return sample["user_id"].astype(str).tolist()

def build_user_histories(df: pd.DataFrame) -> Dict[str, List[str]]:
    df = normalize_interactions(df)
    if "timestamp" in df.columns:
        df = df.sort_values(["user_id", "timestamp"])
    histories: Dict[str, List[str]] = defaultdict(list)
    for row in df[["user_id", "item_id"]].itertuples(index=False):
        histories[str(row.user_id)].append(str(row.item_id))
    return histories

def build_seen_sets(df: pd.DataFrame) -> Dict[str, Set[str]]:
    histories = build_user_histories(df)
    return {u: set(items) for u, items in histories.items()}

def unique_keep_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out = []
    for x in items:
        x = str(x)
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

def unique_keep_last(items: Sequence[str]) -> List[str]:
    """Deduplicate while preserving the most recent occurrence."""
    seen = set()
    out_rev = []
    for x in reversed(list(items)):
        x = str(x)
        if x not in seen:
            seen.add(x)
            out_rev.append(x)
    return list(reversed(out_rev))

def parse_candidates(value) -> List[str]:
    if pd.isna(value):
        return []
    return [x.strip() for x in str(value).split(",") if x.strip()]

def fill_candidates(cands: Iterable[str], fallback: Sequence[str], seen: Set[str] | None = None,
                    k: int = TOPK_CANDIDATES) -> List[str]:
    seen = seen or set()
    out = []
    used = set()
    for x in list(cands) + list(fallback):
        x = str(x)
        if not x or x in used or x in seen:
            continue
        used.add(x)
        out.append(x)
        if len(out) >= k:
            break
    return out

def write_candidate_file(filename: str, records: List[dict]) -> Path:
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CANDIDATE_DIR / filename
    df = pd.DataFrame(records)
    df["user_id"] = df["user_id"].astype(str)
    df["candidates"] = df["candidates"].astype(str)
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")
    return out_path

def read_candidate_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "candidates" not in df.columns and "item_id" in df.columns:
        df = df.rename(columns={"item_id": "candidates"})
    df["user_id"] = df["user_id"].astype(str)
    df["candidates"] = df["candidates"].astype(str)
    return df
