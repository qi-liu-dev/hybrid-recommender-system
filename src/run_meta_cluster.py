"""
run_meta_cluster.py

TIGER-lite / semantic-cluster metadata candidate generator.

Purpose:
    Use item_meta.csv more safely than category_pop by deriving semantic item clusters
    from metadata only, then using train.csv only to learn cluster popularity and user
    cluster preferences.

Output:
    candidates/meta_cluster_top200.csv

Default leakage-safe design:
    - Item semantic representation: item_meta.csv only.
    - Clustering: item_meta.csv only.
    - Cluster popularity: train.csv only.
    - User cluster profile: train.csv only.
    - No test.csv usage by default.

This is "TIGER-lite" rather than full TIGER:
    item_meta text -> TF-IDF/SVD semantic embedding -> KMeans semantic cluster ->
    cluster-aware candidate generation.
"""

import argparse
import ast
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from config import (
    TRAIN_PATH,
    TEST_PATH,
    ITEM_META_PATH,
    SAMPLE_SUBMISSION_PATH,
    CANDIDATE_DIR,
    TOPK_CANDIDATES,
    ensure_dirs,
)


TEXT_COLS = ["main_category", "title", "features", "description", "store"]


def parse_listish_text(x) -> str:
    """Convert list-like metadata strings into clean text."""
    if pd.isna(x):
        return ""

    s = str(x)
    if s in {"[]", "nan", "None"}:
        return ""

    # item_meta features/description may be stored as stringified lists.
    if s.startswith("[") and s.endswith("]"):
        try:
            v = ast.literal_eval(s)
            if isinstance(v, list):
                parts = []
                for item in v:
                    if isinstance(item, dict):
                        parts.extend(str(val) for val in item.values())
                    else:
                        parts.append(str(item))
                s = " ".join(parts)
        except Exception:
            pass

    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"[^A-Za-z0-9&+\-/\. ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def load_item_meta(path: Path) -> pd.DataFrame:
    meta = pd.read_csv(path)
    if "item_id" not in meta.columns:
        raise ValueError("item_meta.csv must contain item_id column.")

    meta["item_id"] = meta["item_id"].astype(str)

    for col in TEXT_COLS:
        if col not in meta.columns:
            meta[col] = ""

    text_parts = []
    for col in TEXT_COLS:
        cleaned = meta[col].map(parse_listish_text)
        # Weight title/category a little more by repeating them.
        if col in {"main_category", "title"}:
            cleaned = cleaned + " " + cleaned
        text_parts.append(cleaned)

    meta["semantic_text"] = text_parts[0]
    for part in text_parts[1:]:
        meta["semantic_text"] = meta["semantic_text"] + " " + part

    meta["semantic_text"] = meta["semantic_text"].str.replace(
        r"\s+", " ", regex=True).str.strip()
    return meta[["item_id", "semantic_text"]].drop_duplicates("item_id")


def read_interactions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"user_id", "item_id", "timestamp"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")

    df = df[["user_id", "item_id", "timestamp"]].copy()
    df["user_id"] = df["user_id"].astype(str)
    df["item_id"] = df["item_id"].astype(str)
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce").fillna(0)
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    return df


def get_target_users() -> List[str]:
    sample = pd.read_csv(SAMPLE_SUBMISSION_PATH)
    if "user_id" not in sample.columns:
        raise ValueError("sample_submission.csv must contain user_id.")
    return sample["user_id"].astype(str).tolist()


def build_user_histories(df: pd.DataFrame) -> Dict[str, List[str]]:
    histories: Dict[str, List[str]] = {}
    for u, g in df.groupby("user_id", sort=False):
        histories[str(u)] = [str(x) for x in g["item_id"].tolist()]
    return histories


def recent_popularity(df: pd.DataFrame, k: int = 2000) -> List[str]:
    """Train-only time-aware global fallback popularity."""
    if df.empty:
        return []

    now = float(df["timestamp"].max())
    delta = np.maximum(now - df["timestamp"].to_numpy(dtype=float), 0.0)

    # Timestamps may be seconds or milliseconds.
    scale = 86400000.0 if now > 10**11 else 86400.0
    days = delta / scale

    # Half-life roughly 180 days.
    weights = np.power(0.5, days / 180.0)

    pop = defaultdict(float)
    for item, w in zip(df["item_id"].astype(str).tolist(), weights):
        pop[item] += float(w)

    return [item for item, _ in sorted(pop.items(), key=lambda x: x[1], reverse=True)[:k]]


def fill_candidates(
    ranked: Sequence[str],
    fallback: Sequence[str],
    seen: Set[str],
    k: int,
) -> List[str]:
    out: List[str] = []
    used: Set[str] = set()

    for source in [ranked, fallback]:
        for item in source:
            item = str(item)
            if not item or item == "nan" or item in seen or item in used:
                continue
            out.append(item)
            used.add(item)
            if len(out) >= k:
                return out

    return out


def build_semantic_clusters(
    meta: pd.DataFrame,
    n_clusters: int,
    max_features: int,
    svd_dim: int,
    random_state: int,
) -> Tuple[Dict[str, int], pd.DataFrame]:
    """Return item_id -> semantic cluster id."""
    print("Building TF-IDF item representations from item_meta.csv only...")
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        min_df=2,
        max_df=0.95,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
    )

    text = meta["semantic_text"].fillna("").astype(str).tolist()
    X = vectorizer.fit_transform(text)

    if X.shape[1] <= 2:
        raise ValueError(
            "Too few TF-IDF features. Check item_meta text columns.")

    n_components = min(svd_dim, X.shape[1] - 1)
    print(f"Reducing TF-IDF with TruncatedSVD: {X.shape[1]} -> {n_components}")
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    Z = svd.fit_transform(X)
    Z = normalize(Z)

    n_clusters = min(n_clusters, max(2, len(meta) // 3))
    print(f"Clustering items into {n_clusters} semantic clusters...")
    km = MiniBatchKMeans(
        n_clusters=n_clusters,
        batch_size=2048,
        n_init=10,
        random_state=random_state,
        verbose=0,
    )
    clusters = km.fit_predict(Z)

    cluster_df = meta[["item_id"]].copy()
    cluster_df["meta_cluster"] = clusters.astype(int)

    item_to_cluster = dict(zip(cluster_df["item_id"].astype(
        str), cluster_df["meta_cluster"].astype(int)))
    return item_to_cluster, cluster_df


def build_cluster_popularity(
    train: pd.DataFrame,
    item_to_cluster: Dict[str, int],
    top_per_cluster: int,
) -> Tuple[Dict[int, List[str]], List[str]]:
    """Build train-only cluster-specific recent popularity."""
    train = train.copy()
    train["cluster"] = train["item_id"].map(item_to_cluster)

    global_fallback = recent_popularity(
        train, k=max(2000, TOPK_CANDIDATES * 10))

    now = float(train["timestamp"].max())
    delta = np.maximum(now - train["timestamp"].to_numpy(dtype=float), 0.0)
    scale = 86400000.0 if now > 10**11 else 86400.0
    days = delta / scale
    time_w = np.power(0.5, days / 180.0)

    cluster_item_scores = defaultdict(lambda: defaultdict(float))

    for item, cluster, w in zip(train["item_id"].astype(str), train["cluster"], time_w):
        if pd.isna(cluster):
            continue
        cluster_item_scores[int(cluster)][item] += float(w)

    cluster_ranked: Dict[int, List[str]] = {}
    for cluster, item_scores in cluster_item_scores.items():
        ranked = [item for item, _ in sorted(
            item_scores.items(), key=lambda x: x[1], reverse=True)]
        cluster_ranked[int(cluster)] = ranked[:top_per_cluster]

    return cluster_ranked, global_fallback


def score_user_by_meta_cluster(
    history: Sequence[str],
    item_to_cluster: Dict[str, int],
    cluster_ranked: Dict[int, List[str]],
    global_fallback: Sequence[str],
    seen: Set[str],
    topk: int,
    max_recent_items: int,
    history_decay: float,
) -> List[str]:
    """Score items in semantic clusters preferred by recent train history."""
    recent_unique = []
    recent_seen = set()

    for item in reversed(list(history)):
        item = str(item)
        if item in recent_seen:
            continue
        if item in item_to_cluster:
            recent_unique.append(item)
            recent_seen.add(item)
        if len(recent_unique) >= max_recent_items:
            break

    scores = defaultdict(float)

    for pos, hist_item in enumerate(recent_unique):
        cluster = item_to_cluster.get(hist_item)
        if cluster is None:
            continue

        h_weight = history_decay ** pos
        candidates = cluster_ranked.get(int(cluster), [])

        for rank, cand in enumerate(candidates):
            if cand in seen:
                continue

            # rank score: top items in the user's semantic clusters receive more weight
            scores[cand] += h_weight / (20.0 + rank + 1.0)

    ranked = [item for item, _ in sorted(
        scores.items(), key=lambda x: x[1], reverse=True)]
    return fill_candidates(ranked, global_fallback, seen, topk)


def write_candidate_file(records: List[dict], output_name: str) -> Path:
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CANDIDATE_DIR / output_name
    pd.DataFrame(records).to_csv(out_path, index=False)
    print(f"[SUCCESS] Wrote {out_path}")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str,
                        default="meta_cluster_top200.csv")
    parser.add_argument("--n-clusters", type=int, default=128)
    parser.add_argument("--max-features", type=int, default=8000)
    parser.add_argument("--svd-dim", type=int, default=64)
    parser.add_argument("--top-per-cluster", type=int, default=800)
    parser.add_argument("--max-recent-items", type=int, default=5)
    parser.add_argument("--history-decay", type=float, default=0.75)
    parser.add_argument("--random-state", type=int, default=42)

    # Default is leakage-safe. Only expose test use as an explicit flag.
    parser.add_argument(
        "--use-test-context",
        action="store_true",
        help="Optional grey-zone mode: use train+test for user profiles and cluster popularity. Default is train-only.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs()

    print("=== TIGER-lite metadata semantic cluster candidate generator ===")
    print("Default mode is train-only for all interaction statistics.")
    print("use_test_context:", args.use_test_context)

    meta = load_item_meta(ITEM_META_PATH)
    train = read_interactions(TRAIN_PATH)

    if args.use_test_context:
        print(
            "[WARNING] Using test.csv in interaction statistics. This is a rule grey area.")
        test = read_interactions(TEST_PATH)
        context_df = pd.concat([train, test], ignore_index=True).sort_values(
            ["user_id", "timestamp"])
    else:
        context_df = train

    item_to_cluster, cluster_df = build_semantic_clusters(
        meta=meta,
        n_clusters=args.n_clusters,
        max_features=args.max_features,
        svd_dim=args.svd_dim,
        random_state=args.random_state,
    )

    cluster_map_path = CANDIDATE_DIR / "meta_cluster_item_assignments.csv"
    cluster_df.to_csv(cluster_map_path, index=False)
    print(f"Saved item cluster assignments to {cluster_map_path}")

    cluster_ranked, global_fallback = build_cluster_popularity(
        train=context_df,
        item_to_cluster=item_to_cluster,
        top_per_cluster=args.top_per_cluster,
    )

    histories = build_user_histories(context_df)
    target_users = get_target_users()

    records = []
    for u in tqdm(target_users, desc="Meta-cluster inference"):
        hist = histories.get(str(u), [])
        seen = set(str(x) for x in hist)

        cands = score_user_by_meta_cluster(
            history=hist,
            item_to_cluster=item_to_cluster,
            cluster_ranked=cluster_ranked,
            global_fallback=global_fallback,
            seen=seen,
            topk=TOPK_CANDIDATES,
            max_recent_items=args.max_recent_items,
            history_decay=args.history_decay,
        )

        records.append({
            "user_id": str(u),
            "candidates": ",".join(cands),
        })

    write_candidate_file(records, args.output)


if __name__ == "__main__":
    main()
