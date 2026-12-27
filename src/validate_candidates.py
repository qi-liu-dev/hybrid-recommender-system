import pandas as pd

from config import CANDIDATE_DIR, REQUIRED_CANDIDATES
from data_utils import read_candidate_file, parse_candidates


def main():
    print("=== Candidate validation ===")
    recent = None
    recent_path = CANDIDATE_DIR / "recent_pop_top200.csv"
    if recent_path.exists():
        recent = read_candidate_file(recent_path)

    for name, filename in REQUIRED_CANDIDATES.items():
        path = CANDIDATE_DIR / filename
        if not path.exists():
            print(f"Missing {name}: {path}")
            continue
        df = read_candidate_file(path)
        lens = df["candidates"].map(lambda x: len(parse_candidates(x)))
        print(
            f"{name}: rows={len(df)}, min_len={lens.min()}, max_len={lens.max()}, path={path}")
        if lens.min() < 10:
            raise ValueError(f"{name} has rows with fewer than 10 candidates.")
        if recent is not None and name in ["sasrec", "lightgcn"]:
            same = df.equals(recent)
            print(f"  equals recent_pop: {same}")
            if same:
                raise ValueError(
                    f"{name} candidate file is identical to recent_pop. This means neural model did not produce real candidates.")


if __name__ == "__main__":
    main()
