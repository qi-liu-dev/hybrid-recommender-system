
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd

from config import CANDIDATE_DIR, SUBMISSION_DIR, SAMPLE_SUBMISSION_PATH, FINAL_TOPK, ensure_dirs


RRF_K = 85

# Base fusion_G weights.
# If you want to include meta_cluster, run with --use-meta-cluster.
BASE_WEIGHTS = {
    "itemknn": 0.25,
    "sasrec": 0.25,
    "recent_pop": 0.45,
    "transition": 0.025,
    "lightgcn": 0.025,
}

META_CLUSTER_WEIGHTS = {
    "itemknn": 0.25,
    "sasrec": 0.25,
    "recent_pop": 0.40,
    "meta_cluster": 0.05,
    "transition": 0.025,
    "lightgcn": 0.025,
}


def parse_candidates(x) -> List[str]:
    if pd.isna(x):
        return []
    return [
        str(i).strip()
        for i in str(x).split(",")
        if str(i).strip() and str(i).strip() != "nan"
    ]


def load_candidate_file(filename: str) -> Dict[str, str]:
    path = CANDIDATE_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing candidate file: {path}")

    df = pd.read_csv(path)
    if not {"user_id", "candidates"}.issubset(df.columns):
        raise ValueError(f"{path} must have user_id,candidates columns.")

    df["user_id"] = df["user_id"].astype(str)
    return dict(zip(df["user_id"], df["candidates"]))


def fill_topk(ranked: Sequence[str], fallback: Sequence[str], k: int) -> List[str]:
    out = []
    used = set()

    for source in [ranked, fallback]:
        for item in source:
            item = str(item)
            if not item or item == "nan" or item in used:
                continue

            out.append(item)
            used.add(item)

            if len(out) >= k:
                return out

    return out


def rrf_rank(candidate_lists: Dict[str, List[str]], weights: Dict[str, float]) -> List[str]:
    scores = defaultdict(float)

    for source, weight in weights.items():
        for rank, item in enumerate(candidate_lists.get(source, [])):
            if not item:
                continue
            scores[item] += float(weight) / (RRF_K + rank + 1)

    return [item for item, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sasrec-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--use-meta-cluster", action="store_true")
    args = parser.parse_args()

    ensure_dirs()

    weights = META_CLUSTER_WEIGHTS if args.use_meta_cluster else BASE_WEIGHTS

    weight_sum = sum(weights.values())
    if abs(weight_sum - 1.0) > 1e-8:
        raise ValueError(f"Weights do not sum to 1: {weights}, sum={weight_sum}")

    candidate_files = {
        "itemknn": "itemknn_top200.csv",
        "sasrec": args.sasrec_file,
        "recent_pop": "recent_pop_top200.csv",
        "transition": "transition_top200.csv",
        "lightgcn": "lightgcn_top200.csv",
    }

    if args.use_meta_cluster:
        candidate_files["meta_cluster"] = "meta_cluster_top200.csv"

    candidate_maps = {
        source: load_candidate_file(filename)
        for source, filename in candidate_files.items()
    }

    sample = pd.read_csv(SAMPLE_SUBMISSION_PATH)
    sample["user_id"] = sample["user_id"].astype(str)

    rows = []

    for _, row in sample.iterrows():
        u = str(row["user_id"])

        candidate_lists = {
            source: parse_candidates(candidate_maps[source].get(u, ""))
            for source in weights
        }

        ranked = rrf_rank(candidate_lists, weights)
        fallback = parse_candidates(candidate_maps["recent_pop"].get(u, ""))
        top10 = fill_topk(ranked, fallback, FINAL_TOPK)

        if len(top10) != FINAL_TOPK:
            raise ValueError(f"user {u} has only {len(top10)} recommendations.")

        if "ID" in sample.columns:
            rows.append({
                "ID": row["ID"],
                "user_id": row["user_id"],
                "item_id": ",".join(top10),
            })
        else:
            rows.append({
                "user_id": row["user_id"],
                "item_id": ",".join(top10),
            })

    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SUBMISSION_DIR / args.output
    pd.DataFrame(rows).to_csv(out_path, index=False)

    print("Wrote:", out_path)
    print("RRF_K:", RRF_K)
    print("Weights:", weights)


if __name__ == "__main__":
    main()
