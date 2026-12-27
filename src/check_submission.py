import pandas as pd

from config import SAMPLE_SUBMISSION_PATH, SUBMISSION_DIR, FINAL_TOPK
from data_utils import load_train, load_test, load_item_meta, parse_candidates

def main():
    sample = pd.read_csv(SAMPLE_SUBMISSION_PATH)
    path = SUBMISSION_DIR / "final_submission.csv"
    sub = pd.read_csv(path)

    print("Checking:", path)
    print("submission shape:", sub.shape)
    print("sample shape:", sample.shape)

    if len(sub) != len(sample):
        raise ValueError(f"Row count mismatch: {len(sub)} vs {len(sample)}")

    required_cols = ["user_id", "item_id"]
    for col in required_cols:
        if col not in sub.columns:
            raise ValueError(f"Missing column: {col}")

    if "ID" in sample.columns:
        if "ID" not in sub.columns:
            raise ValueError("sample has ID column but submission does not.")
        if not (sub["ID"].astype(str).tolist() == sample["ID"].astype(str).tolist()):
            raise ValueError("ID order does not match sample_submission.")
    if not (sub["user_id"].astype(str).tolist() == sample["user_id"].astype(str).tolist()):
        raise ValueError("user_id order does not match sample_submission.")

    train_items = set(load_train()["item_id"].astype(str))
    test_items = set(load_test()["item_id"].astype(str)) if len(load_test()) else set()
    meta = load_item_meta()
    meta_items = set(meta["item_id"].astype(str)) if not meta.empty and "item_id" in meta.columns else set()
    known_items = train_items | test_items | meta_items

    for idx, row in sub.iterrows():
        items = parse_candidates(row["item_id"])
        if len(items) != FINAL_TOPK:
            raise ValueError(f"Row {idx} user {row['user_id']} has {len(items)} items, expected {FINAL_TOPK}: {items}")
        if len(set(items)) != FINAL_TOPK:
            raise ValueError(f"Row {idx} user {row['user_id']} has duplicate items: {items}")
        unknown = [x for x in items if x not in known_items]
        if unknown:
            raise ValueError(f"Row {idx} user {row['user_id']} has unknown items: {unknown[:5]}")

    print("Submission check passed.")

if __name__ == "__main__":
    main()
