import torch
import torch.nn as nn
from .attention import scaled_dot_product_attention
import math

class Banking77Model(nn.Module):
    def __init__(self, vocab_size, d_model, num_classes=77,max_len=32,):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.train_pool = nn.Parameter(torch.randn(d_model))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn1 = nn.Linear(d_model,d_model*4)
        self.ffn2 = nn.Linear(d_model*4,d_model)
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.positional_embedding = nn.Embedding(max_len,d_model)
        self.dropout = nn.Dropout(0.1)
        self.Query = nn.Linear(d_model,d_model)
        self.Key = nn.Linear(d_model,d_model)
        self.Value = nn.Linear(d_model,d_model)
        self.num_classes = num_classes
        self.classifier = nn.Linear(self.d_model,self.num_classes)

    def forward(self,input_ids,keep_mask,lengths):
        if input_ids.shape[1] > self.positional_embedding.num_embeddings:
            raise ValueError("Sequence length exceeds max_len")
        x = self.embedding(input_ids)
        y = torch.arange(input_ids.shape[1]).to(x.device)
        z = self.positional_embedding(y)
        x = x + z
        x = self.dropout(x)
        q = self.Query(x)
        k = self.Key(x)
        v = self.Value(x)
        attended = scaled_dot_product_attention(q,k,v,keep_mask)
        attended = self.dropout(attended)
        x = attended + x
        x = self.norm1(x)
        residual = x
        x = self.ffn1(x)
        x = torch.relu(x)
        x = self.ffn2(x)
        x = residual + x
        x = self.norm2(x)
        scores = torch.matmul(x,self.train_pool)
        scaled_scores = scores / math.sqrt(self.d_model)
        scaled_scores = torch.where(~keep_mask,float("-inf"),scaled_scores)
        pool_weights = torch.softmax(scaled_scores,dim=1).unsqueeze(-1)
        weights_sum = torch.sum(x*pool_weights,dim=1)
        logits = self.classifier(weights_sum)
        return logits
