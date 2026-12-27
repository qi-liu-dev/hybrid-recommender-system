import pandas as pd

from config import TRAIN_PATH, TEST_PATH, ITEM_META_PATH, SAMPLE_SUBMISSION_PATH, ensure_dirs

def main():
    ensure_dirs()

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH) if TEST_PATH.exists() else pd.DataFrame()
    sample = pd.read_csv(SAMPLE_SUBMISSION_PATH)
    meta = pd.read_csv(ITEM_META_PATH) if ITEM_META_PATH.exists() else pd.DataFrame()

    print("=== Dataset validation ===")
    print("train:", train.shape)
    print("test:", test.shape)
    print("sample_submission:", sample.shape)
    print("item_meta:", meta.shape)

    required_train = {"user_id", "item_id", "timestamp"}
    missing = required_train - set(train.columns)
    if missing:
        raise ValueError(f"train.csv missing columns: {missing}")

    required_sample = {"user_id", "item_id"}
    missing = required_sample - set(sample.columns)
    if missing:
        raise ValueError(f"sample_submission.csv missing columns: {missing}")

    n_users = train["user_id"].nunique()
    n_items = train["item_id"].nunique()
    n_inters = len(train)
    print("num_train_interactions:", n_inters)
    print("num_train_users:", n_users)
    print("num_train_items:", n_items)
    print("avg interactions/user:", n_inters / max(n_users, 1))

    if "ID" in sample.columns:
        same = (sample["ID"].astype(str) == sample["user_id"].astype(str)).all()
        print("sample ID equals user_id:", same)

    print("Validation OK.")

if __name__ == "__main__":
    main()
