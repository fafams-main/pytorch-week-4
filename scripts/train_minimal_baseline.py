from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from model.data import load_data
from model.dataloader import load_data_dataloader
from model.metrics import compute_classification_metrics, save_metrics


def majority_baseline(
    split_path: Path = Path("artifacts/splits_dedup_train.json"),
    categories_path: Path = Path("data/task-specific-datasets/banking_data/categories.json"),
    metrics_out: Path = Path("runs/majority_baseline_metrics.json"),
) -> dict:
    train_df, _, _ = load_data()
    splits = json.loads(Path(split_path).read_text(encoding="utf-8"))
    categories = json.loads(Path(categories_path).read_text(encoding="utf-8"))
    label2id = {name: i for i, name in enumerate(categories)}

    train_labels = [label2id[cat] for cat in train_df["category"].iloc[splits["train"]]]
    majority_id = Counter(train_labels).most_common(1)[0][0]

    _, val_loader, _ = load_data_dataloader()
    y_true, y_pred = [], []
    for batch in val_loader:
        labels = batch["labels"].tolist()
        y_true.extend(labels)
        y_pred.extend([majority_id] * len(labels))

    scores = compute_classification_metrics(y_true, y_pred)
    payload = {
        "model_type": "majority_baseline",
        "majority_id": int(majority_id),
        "split_path": str(split_path),
        "num_val_examples": len(y_true),
        **scores,
    }
    save_metrics(metrics_out, payload)
    print(
        f"majority_id={majority_id} val_acc={scores['accuracy']:.4f} "
        f"val_macro_f1={scores['macro_f1']:.4f} saved={metrics_out}"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run and save Banking77 majority baseline.")
    parser.add_argument("--split-file", type=Path, default=Path("artifacts/splits_dedup_train.json"))
    parser.add_argument(
        "--categories-file",
        type=Path,
        default=Path("data/task-specific-datasets/banking_data/categories.json"),
    )
    parser.add_argument("--metrics-out", type=Path, default=Path("runs/majority_baseline_metrics.json"))
    args = parser.parse_args()
    majority_baseline(args.split_file, args.categories_file, args.metrics_out)


if __name__ == "__main__":
    main()