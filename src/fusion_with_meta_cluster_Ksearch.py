from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd

from config import CANDIDATE_DIR, SUBMISSION_DIR, SAMPLE_SUBMISSION_PATH, FINAL_TOPK, ensure_dirs


CANDIDATE_FILES = {
    "itemknn": "itemknn_top200.csv",
    "sasrec": "sasrec_top200.csv",
    "recent_pop": "recent_pop_top200.csv",
    "transition": "transition_top200.csv",
    "lightgcn": "lightgcn_top200.csv",
    "meta_cluster": "meta_cluster_top200.csv",
}

# Known strong fusion_G-style base:
# itemknn 0.25, sasrec 0.25, recent_pop 0.45, transition 0.025, lightgcn 0.025
# meta_cluster weight is taken from recent_pop.
META_WEIGHT_SETTINGS = [
    0.025,
    0.05,
    0.075,
]

# Use the same RRF_K search region that previously worked well.
RRF_K_VALUES = [
    85,
    90,
    95,
    100,
]


def parse_candidates(x) -> List[str]:
    if pd.isna(x):
        return []

    return [
        str(i).strip()
        for i in str(x).split(",")
        if str(i).strip() and str(i).strip() != "nan"
    ]


def load_candidate_map(source: str) -> Dict[str, str]:
    path = CANDIDATE_DIR / CANDIDATE_FILES[source]

    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run the corresponding candidate generator first."
        )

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


def rrf_rank(
    candidate_lists: Dict[str, List[str]],
    weights: Dict[str, float],
    rrf_k: int,
) -> List[str]:
    scores = defaultdict(float)

    for source, weight in weights.items():
        for rank, item in enumerate(candidate_lists.get(source, [])):
            if not item:
                continue

            scores[item] += float(weight) / (rrf_k + rank + 1)

    return [item for item, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


def make_weights(meta_weight: float) -> Dict[str, float]:
    # Take meta_cluster weight from recent_pop only.
    weights = {
        "itemknn": 0.25,
        "sasrec": 0.25,
        "recent_pop": 0.45 - meta_weight,
        "meta_cluster": meta_weight,
        "transition": 0.025,
        "lightgcn": 0.025,
    }

    weight_sum = sum(weights.values())
    if abs(weight_sum - 1.0) > 1e-8:
        raise ValueError(f"Weights do not sum to 1: {weights}, sum={weight_sum}")

    return weights


def make_submission(
    weights: Dict[str, float],
    rrf_k: int,
    filename: str,
    candidate_maps: Dict[str, Dict[str, str]],
    sample: pd.DataFrame,
) -> Path:
    rows = []

    for _, row in sample.iterrows():
        user_id = str(row["user_id"])

        candidate_lists = {
            source: parse_candidates(candidate_maps[source].get(user_id, ""))
            for source in weights
        }

        ranked = rrf_rank(candidate_lists, weights, rrf_k)

        # Use recent_pop as stable fallback.
        fallback = parse_candidates(candidate_maps["recent_pop"].get(user_id, ""))
        top10 = fill_topk(ranked, fallback, FINAL_TOPK)

        if len(top10) != FINAL_TOPK:
            raise ValueError(
                f"user {user_id} has only {len(top10)} recommendations in {filename}"
            )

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
    out_path = SUBMISSION_DIR / filename
    pd.DataFrame(rows).to_csv(out_path, index=False)

    print(f"Wrote: {out_path}")
    return out_path


def main() -> None:
    ensure_dirs()

    sample = pd.read_csv(SAMPLE_SUBMISSION_PATH)
    sample["user_id"] = sample["user_id"].astype(str)

    candidate_maps = {
        source: load_candidate_map(source)
        for source in CANDIDATE_FILES
    }

    manifest_rows = []

    for rrf_k in RRF_K_VALUES:
        for meta_weight in META_WEIGHT_SETTINGS:
            weights = make_weights(meta_weight)

            meta_tag = int(round(meta_weight * 1000))
            filename = f"fusion_G_K{rrf_k}_metacluster{meta_tag:03d}.csv"

            print(f"\n[Running] RRF_K={rrf_k}, meta_cluster={meta_weight}")
            out_path = make_submission(weights, rrf_k, filename, candidate_maps, sample)

            row = {
                "filename": out_path.name,
                "rrf_k": rrf_k,
                "meta_cluster_weight": meta_weight,
            }
            row.update(weights)
            manifest_rows.append(row)

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = SUBMISSION_DIR / "meta_cluster_Ksearch_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    print("\nDone.")
    print("Manifest:", manifest_path)


if __name__ == "__main__":
    main()
