from typing import Sequence
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .tokenizer import encode

class Banking77Dataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        indices: Sequence[int],
        stoi: dict[str, int],
        label2id: dict[str, int],
        max_len: int = 32,
        pad_id: int = 0,
        unk_id: int = 1,
    ) -> None:
        self.texts = df["text"].iloc[list(indices)].tolist()
        self.labels = [label2id[cat] for cat in df["category"].iloc[list(indices)].tolist()]
        self.stoi = stoi
        self.max_len = max_len
        self.pad_id = pad_id
        self.unk_id = unk_id

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx,):
        return encode(self.texts[idx],self.stoi, self.max_len), self.labels[idx] 