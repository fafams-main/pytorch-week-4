import json
from .vocab import text_normalizer

def load_vocabulary(vocab_path):

    with open(vocab_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    stoi = data["stoi"]
    itos = data["itos"]
    metadata = data["metadata"]

    return stoi, itos, metadata

def encode(text, stoi, max_len=None, pad_id=0, unk_id=1):

    text = text_normalizer(text)
    tokens = text.split()
    ids = [stoi.get(tok,unk_id) for tok in tokens] 

    if max_len is not None:
        truncate = ids[:max_len]
        missing = max_len - len(truncate)
        padded_ids = truncate + [pad_id] * missing 

        return padded_ids 
    
    return ids

def decode(ids, itos, skip_pad=True):
    words = []
    for idx in ids:
        word = itos[idx]
        if skip_pad is True and word == "<pad>":
            pass
        else:
            words.append(word)
    return " ".join(words)
        

