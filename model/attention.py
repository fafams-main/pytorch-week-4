import torch
import torch.nn as nn
import math

def scaled_dot_product_attention(q,k,v,keep_mask):
    if keep_mask.dtype != torch.bool:
        raise TypeError ("keep mask must be boolean")

    keep_mask = keep_mask.unsqueeze(1)
    scores = torch.matmul(q,k.transpose(-2,-1))
    d_k = k.shape[-1]
    new_scores = scores / math.sqrt(d_k)
    new_scores = torch.where(~keep_mask,float("-inf"),new_scores)
    has_valid_keys = keep_mask.any(dim=-1, keepdim=True)
    new_scores = torch.where(~has_valid_keys,0,new_scores)
    attention_weights = torch.softmax(new_scores,dim=-1)
    attention_weights = torch.where(~has_valid_keys,0,attention_weights)
    weighted_sum = torch.matmul(attention_weights,v)
    return weighted_sum


