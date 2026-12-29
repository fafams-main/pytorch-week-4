import argparse
import json
from collections import Counter
from pathlib import Path
import pandas as pd
from .data import load_data
import re



def text_normalizer(text)->str:
    if text is None or pd.isna(text):
        return ""
    return " ".join(re.sub(r"([?,!.:;()/])", r" \1 ", str(text).lower()).split())

def vocabulary(train_df: pd.DataFrame,train_indices,min_freq=2):
    special_tokens = {"<pad>", "<unk>"}
    vocab = Counter()
    train_text_col = train_df["text"]
    
    train_text =[
        text_normalizer(train_text_col.iloc[i])
        for i in train_indices
        if text_normalizer(train_text_col.iloc[i]) != ""
    ]

    for text in train_text:
        vocab.update(text.split())

    filtered_vocab = [
        (token,count)
        for token, count in vocab.items()
        if count >= min_freq and token not in special_tokens
    ]
    frequent_pair = sorted(
        filtered_vocab,key=lambda item:(-item[1], item[0])
    )

    itos = ["<pad>", "<unk>"] + [item[0] for item in frequent_pair ]
    stoi = {token:index for index, token in enumerate(itos)}

    metadata = {
        "min_freq":min_freq,
        "special_tokens":["<pad>","<unk>"],
        "total_tokens":len(vocab),
        "kept_tokens":len(filtered_vocab),
    }
    return stoi, itos , metadata 

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a training-split vocabulary JSON artifact for Banking77."
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        required=True,
        help="Path to JSON file containing split indices (uses splits['train'] only).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/vocab.json"),
        help="Destination path for the vocabulary JSON artifact.",
    )
    parser.add_argument(
        "--min-freq",
        type=int,
        default=2,
        help="Minimum token frequency in the training split (must be >= 1).",
    )
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    if args.min_freq < 1:
        raise ValueError("--min-freq must be >= 1")

    train_df, _test_df, _categories = load_data()

    with args.split_file.open("r", encoding="utf-8") as f:
        splits = json.load(f)

    train_indices = splits["train"]
    stoi, itos, metadata = vocabulary(
        train_df=train_df,
        train_indices=train_indices,
        min_freq=args.min_freq,
    )

    if stoi.get("<pad>") != 0 or stoi.get("<unk>") != 1 or len(itos) != len(stoi):
        raise ValueError("Vocabulary invariant check failed.")

    artifact = {
        "stoi": stoi,
        "itos": itos,
        "metadata": metadata,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()