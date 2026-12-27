
import pandas as pd
from config import TOPK_CANDIDATES, ensure_dirs
from data_utils import (
    get_target_users, load_context,
    build_user_histories, fill_candidates, write_candidate_file,
)
from run_itemknn import recent_popularity


def main():
    ensure_dirs()
    context = load_context(use_test=True)
    fallback = recent_popularity(context, TOPK_CANDIDATES)
    histories = build_user_histories(context)
    target_users = [str(u) for u in get_target_users()]
    records = []
    for u in target_users:
        hist = [str(x) for x in histories.get(u, [])]
        seen = set(hist)
        # for zero shot, recent_pop
        cands = fill_candidates(fallback, fallback, seen, TOPK_CANDIDATES)
        records.append({"user_id": u, "candidates": ",".join(cands)})
    write_candidate_file("recent_pop_top200.csv", records)


if __name__ == "__main__":
    main()
