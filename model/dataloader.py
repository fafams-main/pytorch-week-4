
import torch
from torch.utils.data import DataLoader
import json
from .data import load_data 
from .dataset import Banking77Dataset
from pathlib import Path

torch.manual_seed(67)

batch_size = 32

def make_collate_fn(pad_id=0):
    def collate_fn(batch):
        sequences = []
        lengths = []
        labels = []
        batch_size = len(batch)
        for ids, label in batch:
            while len(ids) > 1 and ids[-1] == pad_id :
                ids = ids[:-1]
            sequences.append(ids)
            lengths.append(len(ids))
            labels.append(label)

        max_len = max(lengths) if lengths else 1
        input_ids = torch.full((batch_size,max_len),pad_id,dtype=torch.long)
        keep_mask = torch.zeros((batch_size, max_len),dtype=torch.bool)
        for i, seq in enumerate(sequences):
            L = len(seq)
            input_ids[i,:L] = torch.tensor(seq, dtype=torch.long)
            keep_mask[i,:L] = True
        lengths = torch.tensor(lengths,dtype=torch.long)
        labels = torch.tensor(labels,dtype=torch.long)
        return {
            "input_ids":input_ids,
            "keep_mask":keep_mask,
            "lengths":lengths,
            "labels":labels,
        }
    return collate_fn



def create_dataloaders(
    stoi: dict[str, int],
    label2id: dict[str, int],
    split_path: Path = Path("split.json"),
    batch_size: int = 32,
    max_len: int = 32,
    pad_id: int = 0,
    unk_id: int = 1,
    num_workers: int = 0,
    seed: int = 67,
):
    train_df, test_df, _ = load_data()
    splits = json.loads(split_path.read_text(encoding="utf-8"))

    train_ds = Banking77Dataset(
        train_df, splits["train"], stoi, label2id,
        max_len=max_len, pad_id=pad_id, unk_id=unk_id,
    )
    val_ds = Banking77Dataset(
        train_df, splits["validation"], stoi, label2id,
        max_len=max_len, pad_id=pad_id, unk_id=unk_id,
    )
    test_ds = Banking77Dataset(
        test_df, splits["test"], stoi, label2id,
        max_len=max_len, pad_id=pad_id, unk_id=unk_id,
    )

    collate_fn = make_collate_fn(pad_id=pad_id)
    generator = torch.Generator().manual_seed(seed)
    persistent = num_workers > 0

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=num_workers,
        persistent_workers=persistent,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=persistent,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=persistent,
        collate_fn=collate_fn,
    )

    return train_loader, val_loader, test_loader


def load_data_dataloader(
    vocab_path: Path = Path("artifacts/vocab.json"),
    categories_path: Path = Path("data/task-specific-datasets/banking_data/categories.json"),
    split_path: Path = Path("split.json"),
    batch_size: int = 32,
    max_len: int = 32,
    num_workers: int = 0,
    seed: int = 67,
):
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    stoi = vocab["stoi"] if "stoi" in vocab else vocab
    pad_id = stoi.get("<pad>", 0)
    unk_id = stoi.get("<unk>", 1)

    categories = json.loads(categories_path.read_text(encoding="utf-8"))
    label2id = {name: idx for idx, name in enumerate(categories)}

    return create_dataloaders(
        stoi=stoi,
        label2id=label2id,
        split_path=split_path,
        batch_size=batch_size,
        max_len=max_len,
        pad_id=pad_id,
        unk_id=unk_id,
        num_workers=num_workers,
        seed=seed,
    )