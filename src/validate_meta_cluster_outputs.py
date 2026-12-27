from __future__ import annotations

"""
validate_meta_cluster_outputs.py

Validate TIGER-lite meta_cluster candidates and submissions.
"""

from pathlib import Path
import pandas as pd

from config import CANDIDATE_DIR, SUBMISSION_DIR, SAMPLE_SUBMISSION_PATH, TRAIN_PATH, TEST_PATH


def parse_candidates(x):
    if pd.isna(x):
        return []
    return [str(i).strip() for i in str(x).split(",") if str(i).strip() and str(i).strip() != "nan"]


def item_universe():
    items = set()
    for path in [TRAIN_PATH, TEST_PATH]:
        if Path(path).exists():
            df = pd.read_csv(path, usecols=["item_id"])
            items.update(df["item_id"].astype(str).tolist())
    return items


def validate_submission(path: Path, sample: pd.DataFrame, items: set[str]):
    df = pd.read_csv(path)
    errors = []

    if len(df) != len(sample):
        errors.append(f"row count mismatch: {len(df)} vs {len(sample)}")

    if "ID" in sample.columns:
        if "ID" not in df.columns:
            errors.append("missing ID column")
        elif df["ID"].astype(str).tolist() != sample["ID"].astype(str).tolist():
            errors.append("ID order mismatch")

    if "user_id" not in df.columns:
        errors.append("missing user_id column")
    elif df["user_id"].astype(str).tolist() != sample["user_id"].astype(str).tolist():
        errors.append("user_id order mismatch")

    if "item_id" not in df.columns:
        errors.append("missing item_id column")
    else:
        bad_len = []
        dup = []
        unknown = []
        for idx, x in enumerate(df["item_id"].tolist()):
            recs = parse_candidates(x)
            if len(recs) != 10:
                bad_len.append(idx)
            if len(recs) != len(set(recs)):
                dup.append(idx)
            miss = [it for it in recs if it not in items]
            if miss:
                unknown.append((idx, miss[:3]))

        if bad_len:
            errors.append(f"{len(bad_len)} rows do not have exactly 10 items; first={bad_len[:5]}")
        if dup:
            errors.append(f"{len(dup)} rows have duplicates; first={dup[:5]}")
        if unknown:
            errors.append(f"{len(unknown)} rows have unknown items; first={unknown[:3]}")

    return errors


def validate_candidate(path: Path, sample: pd.DataFrame):
    df = pd.read_csv(path)
    errors = []

    if not {"user_id", "candidates"}.issubset(df.columns):
        errors.append("candidate file must have user_id,candidates columns")
    if len(df) != len(sample):
        errors.append(f"candidate row count mismatch: {len(df)} vs {len(sample)}")
    if df["user_id"].astype(str).tolist() != sample["user_id"].astype(str).tolist():
        errors.append("candidate user_id order mismatch")

    short = []
    for idx, x in enumerate(df["candidates"].tolist()):
        if len(parse_candidates(x)) < 10:
            short.append(idx)
    if short:
        errors.append(f"{len(short)} candidate rows have fewer than 10 items; first={short[:5]}")

    return errors


def main():
    sample = pd.read_csv(SAMPLE_SUBMISSION_PATH)
    sample["user_id"] = sample["user_id"].astype(str)
    items = item_universe()

    rows = []

    cand = CANDIDATE_DIR / "meta_cluster_top200.csv"
    if cand.exists():
        e = validate_candidate(cand, sample)
        rows.append({"file": str(cand), "type": "candidate", "ok": len(e) == 0, "errors": " | ".join(e)})
    else:
        rows.append({"file": str(cand), "type": "candidate", "ok": False, "errors": "missing file"})

    for path in sorted(SUBMISSION_DIR.glob("*metacluster*.csv")):
        if path.name.endswith("manifest.csv"):
            continue
        e = validate_submission(path, sample, items)
        rows.append({"file": str(path), "type": "submission", "ok": len(e) == 0, "errors": " | ".join(e)})

    report = pd.DataFrame(rows)
    out_path = SUBMISSION_DIR / "meta_cluster_validation_report.csv"
    report.to_csv(out_path, index=False)
    print(report.to_string(index=False))
    print("Saved:", out_path)

    if not report["ok"].all():
        raise SystemExit("Validation failed.")


if __name__ == "__main__":
    main()
