from __future__ import annotations

import torch
import torch.nn as nn


class EmbeddingIntentClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 77,
        d_model: int = 128,
        pad_id: int = 0,
        hidden_size: int = 64
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.d_model = d_model
        self.pad_id = pad_id

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.classifier = nn.Linear(d_model, hidden_size)
        self.classifier_2 = nn.Linear(hidden_size,num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        keep_mask: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        emb = self.embedding(input_ids)  

        if keep_mask is not None:
            weights = keep_mask.to(dtype=emb.dtype, device=emb.device).unsqueeze(-1)
            summed = (emb * weights).sum(dim=1)
            if lengths is not None:
                denom = lengths.to(dtype=emb.dtype, device=emb.device).clamp(min=1.0).unsqueeze(-1)
            else:
                denom = weights.sum(dim=1).clamp(min=1.0)
            pooled = summed / denom
        else:
            pooled = emb.mean(dim=1)

        hidden = self.classifier(pooled)
        relu = nn.ReLU()(hidden)
        logits = self.classifier_2(relu)
        return logits