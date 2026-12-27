import pandas as pd

from config import TRAIN_PATH, RECBOL_DATA_DIR, ensure_dirs


def main():
    ensure_dirs()
    out_dir = RECBOL_DATA_DIR / "my_dataset"
    out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(TRAIN_PATH)
    train = train.dropna(subset=["user_id", "item_id", "timestamp"]).copy()

    train["user_id"] = train["user_id"].astype(str)
    train["item_id"] = train["item_id"].astype(str)
    train["timestamp"] = pd.to_numeric(train["timestamp"], errors="coerce")
    train = train.dropna(subset=["timestamp"])

    train = train.sort_values(["user_id", "timestamp"])

    # Remove only identical rows, while retaining multiple entries for the same item
    train = train.drop_duplicates(["user_id", "item_id", "timestamp"])

    recbole_df = train.rename(columns={
        "user_id": "user_id:token",
        "item_id": "item_id:token",
        "timestamp": "timestamp:float",
    })
    recbole_df = recbole_df[["user_id:token",
                             "item_id:token", "timestamp:float"]]

    out_path = out_dir / "my_dataset.inter"
    recbole_df.to_csv(out_path, sep="\t", index=False)

    print(f"Saved RecBole training file to: {out_path}")
    print(f"Rows: {len(recbole_df)}")
    print("Important: this file is built from train.csv only, not test.csv.")


if __name__ == "__main__":
    main()
