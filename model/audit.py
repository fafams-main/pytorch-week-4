import argparse
import json
from collections import Counter
from pathlib import Path
import pandas as pd
import numpy as np
from .data import load_data
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity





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

    if len(categories) != 77:
        raise ValueError("Expected categories:77")

    label_to_id = {name: idx for idx, name in enumerate(categories)}

    train_id = train_df["category"].map(label_to_id)
    test_id = test_df["category"].map(label_to_id)

    if train_id.isna().any():
        raise ValueError("unmapped category found in train")

    if test_id.isna().any():
        raise ValueError("unmapped category found in test")

    if set(splits["train"]) & set(splits["validation"]):
        raise ValueError("same rows are existing")
    if len(splits["train"]) + len(splits["validation"]) != len(train_df):
        raise ValueError("missing or duplicate rows") 

    train_split_ids = [train_id.iloc[i] for i in splits["train"]]
    val_split_ids = [train_id.iloc[i] for i in splits["validation"]]

    train_counts = Counter(train_split_ids)
    val_counts = Counter(val_split_ids)
    test_counts = Counter(test_id)

    train_class_count = [train_counts[i] for i in range(len(categories))]
    val_class_count = [val_counts[i] for i in range(len(categories))]
    test_class_count = [test_counts[i] for i in range(len(categories))]

    val_count_missing = [
        categories[i] for i  in range(len(categories)) if val_class_count[i] == 0
    ]

    train_series = pd.Series(train_class_count,dtype="int64")
    train_class = {
        "train_min": int(train_series.min()),
        "train_max": int(train_series.max()),
        "train_median": float(train_series.median()),
        "val_count_missing": val_count_missing,
        "per_class":{
            categories[i]:{
            "train": int(train_class_count[i]),
            "validation":int(val_class_count[i]),
            "test": int(test_class_count[i]),
        }
        for i in range(len(categories))
        },
    }

    def text_normalizer(text)->str:
        if text is None or pd.isna(text):
            return ""
        return " ".join(str(text).lower().split()).strip()

    train_text_col = train_df["text"]
    test_text_col = test_df["text"]


    train_text ={
        text_normalizer(train_text_col.iloc[i])
        for i in splits["train"]
    }
    val_text ={
        text_normalizer(train_text_col.iloc[i])
        for i in splits["validation"]
    }
    test_text ={
        text_normalizer(test_text_col.iloc[i])
        for i in splits["test"]
    }

    for d in (train_text,val_text,test_text):
        d.discard("")

    duplicates = {
        "train_validation":len(train_text & val_text),
        "train_test":len(train_text & test_text),
        "validation_test":len(val_text & test_text),
    }

    train_texts = sorted(train_text)
    val_texts = sorted(val_text)
    test_texts = sorted(test_text)


    def count_near_duplicates(
        a_mat,
        b_mat,
        *,
        threshold: float = 0.85,
        batch_size: int = 512,
)   -> dict[str, int | float]:
        if a_mat.shape[0] == 0 or b_mat.shape[0] == 0:
            return {"threshold": threshold, "a_rows_matched": 0, "pair_hits_above_threshold": 0}

        matched_rows = 0
        pair_hits = 0

        for start in range(0, a_mat.shape[0], batch_size):
            end = min(start + batch_size, a_mat.shape[0])
            sims = cosine_similarity(a_mat[start:end], b_mat)  # shape: (batch, len(b))
            hits = sims >= threshold
            matched_rows += int(hits.any(axis=1).sum())
            pair_hits += int(hits.sum())

        return {
            "threshold": threshold,
            "a_rows_matched": matched_rows,
            "pair_hits_above_threshold": pair_hits,
    }

    near_duplicates = {}

    if train_text and val_text and test_text:
        vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
        )
        train_mat = vectorizer.fit_transform(train_texts)
        val_mat = vectorizer.transform(val_texts)
        test_mat = vectorizer.transform(test_texts)

        threshold = 0.85
        near_duplicates = {
            "train_validation": count_near_duplicates(train_mat, val_mat, threshold=threshold),
            "train_test": count_near_duplicates(train_mat, test_mat, threshold=threshold),
            "validation_test": count_near_duplicates(val_mat, test_mat, threshold=threshold),
        }

    def top_near_duplicate_pairs(
        a_texts: list[str],
        b_texts: list[str],
        a_mat,
        b_mat,
        *,
        threshold: float = 0.85,
        top_k: int = 5,
        batch_size: int = 512,
        exclude_exact: bool = True,
    ) -> list[dict[str, object]]:
        matches: list[tuple[float, int, int]] = []

        for start in range(0, a_mat.shape[0], batch_size):
            end = min(start + batch_size, a_mat.shape[0])
            sims = cosine_similarity(a_mat[start:end], b_mat)

            row_offsets, b_indices = np.where(sims >= threshold)
            for offset, b_idx in zip(row_offsets.tolist(), b_indices.tolist()):
                score = float(sims[offset, b_idx])
                if exclude_exact and score >= 0.9999:
                    continue
                a_idx = start + offset
                matches.append((score, a_idx, b_idx))

        matches.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "similarity": round(score, 4),
                "a": a_texts[a_idx],
                "b": b_texts[b_idx],
            }
            for score, a_idx, b_idx in matches[:top_k]
        ]

    samples = {
        "train_validation": top_near_duplicate_pairs(
            train_texts, val_texts, train_mat, val_mat, threshold=threshold, top_k=5
        ),
        "train_test": top_near_duplicate_pairs(
            train_texts, test_texts, train_mat, test_mat, threshold=threshold, top_k=5
        ),
    }

    for pair_name, items in samples.items():
        print(f"[near-dup samples:{pair_name}]", flush=True)
        for item in items:
            print(f"  {item['similarity']:.4f} | {item['a']!r} <-> {item['b']!r}", flush=True)

    def compute_length_stats(texts: pd.Series) -> dict[str, int | float]:
        char_length = texts.fillna("").astype(str).str.len()
        word_length = texts.fillna("").astype(str).str.split().str.len()
        return{
            "char_min": int(char_length.min()),
            "char_median":float(char_length.median()),
            "char_max":int(char_length.max()),
            "word_min":int(word_length.min()),
            "word_max":int(word_length.max()),
            "word_median":float(word_length.median()),
        }
    text_lengths = {
        "train":compute_length_stats(train_df.iloc[splits["train"]]["text"]),
        "validation":compute_length_stats(train_df.iloc[splits["validation"]]["text"]),
        "test":compute_length_stats(test_df["text"]),
    }


    reports = {
            "counts": {
            "train": len(splits["train"]),
            "validation": len(splits["validation"]),
            "test": len(test_df),
            "categories": len(categories),
        },
        "train_class":train_class,
        "duplicates":duplicates,
        "near_duplicates":near_duplicates,
        "text_lengths":text_lengths,
    }

    args.out.write_text(json.dumps(reports, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()