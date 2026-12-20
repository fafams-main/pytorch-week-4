
import torch
import os
from sklearn.model_selection import train_test_split
from torch.utils.data import  Subset
import json
import argparse
from datasets import load_dataset
import json
from pathlib import Path
import pandas as pd


torch.manual_seed(67)



def load_data():
    data_dir = Path("data/task-specific-datasets/banking_data")
    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"
    categories_path = data_dir / "categories.json"

    print(
        f"[check] exists: train={train_path.exists()} test={test_path.exists()} cats={categories_path.exists()}",
        flush=True,
    )
    print(f"[load] reading {train_path}...", flush=True)

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    categories = json.loads(categories_path.read_text(encoding="utf-8"))

    print(
        f"[loaded] train={len(train_df)} test={len(test_df)} cols={list(train_df.columns)} cats={len(categories)}",
        flush=True,
    )
    print(f"[sample] {train_df.iloc[0].to_dict()}", flush=True)

    return train_df , test_df , categories



def split_data(train_df):
    test_size = 0.20
    random_state = 67

    indices = list(range(len(train_df)))
    labels = train_df["category"]

    train_idx, val_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=labels
    )

    train_subset = Subset(train_df, train_idx)
    val_subset = Subset(train_df, val_idx)

    assert set(train_idx).isdisjoint(set(val_idx)), "Train and val overlap!"
    assert len(train_idx) + len(val_idx) == len(train_df), "Row count mismatch!"

    print("Train/validation disjoint:", set(train_idx).isdisjoint(set(val_idx)))
    print("Train samples:", len(train_idx))
    print("Validation samples:", len(val_idx))

    print(
        f"[split] train={len(train_idx)} val={len(val_idx)} "
        f"classes={len(set(labels))}",
        flush=True,
    )

    return train_subset, val_subset, train_idx, val_idx


def save_split_indices(train_idx, val_idx, test_idx, output_path):
    split_indices = {
        "train": train_idx,
        "validation": val_idx,
        "test": test_idx
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    with open(output_path, "w") as file:
        json.dump(split_indices, file, indent=4)

    print(f"Split indices saved in {output_path}")



def parse_args():
    parser = argparse.ArgumentParser(
        description="PolyAI banking77 task-specific-dataset"
    )

    parser.add_argument(
        "--split",
        action="store_true",
        help="Generate and save dataset split indices"
    )

    parser.add_argument(
        "--out",
        type=str,
        default="split.json",
        help="Output JSON file for split indices"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.split:
        train_df, test_df, categories = load_data()
        label_to_id = {name: i for i, name in enumerate(categories)}
        labels = train_df["category"].map(label_to_id)
        assert not labels.isna().any(), "Found unmapped category values!"

        indices = list(range(len(train_df)))
        train_idx, val_idx = train_test_split(
            indices,
            test_size=0.20,
            random_state=67,
            stratify=labels,
        )
        assert set(train_idx).isdisjoint(set(val_idx)), "Train and val overlap!"
        assert len(train_idx) + len(val_idx) == len(train_df), "Row count mismatch!"

        test_idx = list(range(len(test_df)))
        save_split_indices(train_idx, val_idx, test_idx, args.out)
        print(f"[split] train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}", flush=True)
    else:
        print("Use --split to generate the dataset split.")


if __name__ == "__main__":
    main()