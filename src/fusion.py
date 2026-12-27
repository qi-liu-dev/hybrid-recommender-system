from collections import defaultdict

import pandas as pd

from config import (
    CANDIDATE_DIR, SUBMISSION_DIR, SAMPLE_SUBMISSION_PATH,
    FUSION_WEIGHTS, REQUIRED_CANDIDATES, FINAL_TOPK, TOPK_CANDIDATES, ensure_dirs
)
from data_utils import read_candidate_file, parse_candidates, fill_candidates

RRF_K = 20
REQUIRE_ALL = True

def load_candidate_maps():
    maps = {}
    missing = []
    for name, filename in REQUIRED_CANDIDATES.items():
        path = CANDIDATE_DIR / filename
        if not path.exists():
            missing.append(str(path))
            continue
        df = read_candidate_file(path)
        maps[name] = dict(zip(df["user_id"], df["candidates"]))

    if missing and REQUIRE_ALL:
        raise FileNotFoundError(
            "Missing required candidate files for the requested 5-source fusion:\n"
            + "\n".join(missing)
            + "\nRun all candidate generators first."
        )
    return maps

def main():
    ensure_dirs()
    sample = pd.read_csv(SAMPLE_SUBMISSION_PATH)
    target_users = sample["user_id"].astype(str).tolist()

    candidate_maps = load_candidate_maps()

    print("=== Hybrid RRF fusion ===")
    print("Weights:")
    for k, v in FUSION_WEIGHTS.items():
        print(f"  {k}: {v}")

    global_path = CANDIDATE_DIR / "global_pop_top200.csv"
    global_map = {}
    if global_path.exists():
        gdf = read_candidate_file(global_path)
        global_map = dict(zip(gdf["user_id"], gdf["candidates"]))

    final_records = []
    for u in target_users:
        scores = defaultdict(float)

        for source_name, cand_map in candidate_maps.items():
            weight = FUSION_WEIGHTS[source_name]
            cands = parse_candidates(cand_map.get(u, ""))
            for rank, item in enumerate(cands):
                if not item:
                    continue
                scores[str(item)] += weight / (RRF_K + rank + 1)

        ranked = [item for item, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]
        fallback = parse_candidates(global_map.get(u, ""))
        top_items = fill_candidates(ranked, fallback, seen=set(), k=FINAL_TOPK)

        if len(top_items) != FINAL_TOPK:
            raise ValueError(f"User {u} has only {len(top_items)} final items.")

        final_records.append({
            "user_id": u,
            "item_id": ",".join(top_items),
        })

    out = pd.DataFrame(final_records)
    if "ID" in sample.columns:
        # Preserve exact sample order and ID column.
        out = sample[["ID", "user_id"]].astype({"user_id": str}).merge(out, on="user_id", how="left")
    else:
        out = sample[["user_id"]].astype({"user_id": str}).merge(out, on="user_id", how="left")

    out_path = SUBMISSION_DIR / "final_submission.csv"
    out.to_csv(out_path, index=False)
    print(f"Saved final submission to: {out_path}")
    print(out.head())

if __name__ == "__main__":
    main()
