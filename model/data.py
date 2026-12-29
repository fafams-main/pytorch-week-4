import argparse
import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(data_dir: Path = Path("data/task-specific-datasets/banking_data")):
    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    categories = json.loads((data_dir / "categories.json").read_text(encoding="utf-8"))
    return train_df, test_df, categories


def dedupe_train_indices(train_df: pd.DataFrame, text_normalizer=None):
    before = len(train_df)
    key_col = "__dedup_text__"
    work = pd.DataFrame({
        key_col: train_df["text"].map(text_normalizer) if text_normalizer else train_df["text"],
        "category": train_df["category"],
    })
    kept_idx = work.drop_duplicates(subset=[key_col, "category"], keep="first").index.tolist()
    dropped = before - len(kept_idx)
    print(f"[dedup train] before={before} after={len(kept_idx)} dropped={dropped}", flush=True)
    return kept_idx


def save_split_indices(train_idx, val_idx, test_idx, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"train": train_idx, "validation": val_idx, "test": test_idx}
    output_path.write_text(json.dumps(payload, indent=4), encoding="utf-8")
    print(f"[saved] {output_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Banking77 split generator")
    parser.add_argument("--split", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("split.json"))
    parser.add_argument("--seed", type=int, default=67)
    args = parser.parse_args()

    if not args.split:
        print("Use --split to generate the dataset split.")
        return

    train_df, test_df, categories = load_data()
    label_to_id = {name: i for i, name in enumerate(categories)}
    labels = train_df["category"].map(label_to_id)
    assert not labels.isna().any(), "Found unmapped category values!"

    # Optional: pass your text_normalizer from model.vocab here
    kept_train_idx = dedupe_train_indices(train_df, text_normalizer=None)
    kept_labels = labels.iloc[kept_train_idx]

    train_idx, val_idx = train_test_split(
        kept_train_idx,
        test_size=0.20,
        random_state=args.seed,
        stratify=kept_labels,
    )
    assert set(train_idx).isdisjoint(set(val_idx))

    test_idx = list(range(len(test_df)))
    save_split_indices(train_idx, val_idx, test_idx, args.out)


if __name__ == "__main__":
    main()