import argparse
import json
from collections import Counter
from pathlib import Path
import pandas as pd
from .data import load_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit Banking77 splits, labels, duplicates, and text lengths."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/task-specific-datasets/banking_data"),
        help="Directory containing train.csv, test.csv, and categories.json",
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        default=Path("splits/banking77_split.json"),
        help="Path to the locked split indices JSON",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/banking77_audit.json"),
        help="Output JSON path for the audit report",
    )
    return parser.parse_args()

def main():
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    train_df, test_df, categories = load_data()
    with args.split_file.open("r", encoding="utf-8") as f:
        splits = json.load(f)

    print(
        f"[splits] train={len(splits['train'])} "
        f"val={len(splits['validation'])} "
        f"test={len(splits['test'])} "
        f"cats={len(categories)}",
        flush=True,
    )


if __name__ == "__main__":
    main()