import torch
import json

# tensor.dtype      # 型
# tensor.device     # 位置する装置
# tensor.to(...)    # 型または装置変換
# tensor.tolist()   # pythonリストに変換

# t = torch.tensor([1, 2, 3], dtype=torch.int64)
# f = t.to(dtype=torch.float32, device="cpu")
# print(f, type(f), f.shape, f.dtype, f.device)

def prepare_batch(token_ids, token_embeddings):
    tokens = torch.tensor(token_ids, dtype=torch.int64, device="cpu")
    embeddings = torch.tensor(token_embeddings, dtype=torch.float32, device="cpu")

    # tokens_cpu = tokens.to(device="cpu")
    # embeddings_cpu = embeddings.to(device="cpu")

    sentence_embeddings = embeddings.mean(dim=1)

    return [
        (tokens.shape, tokens.dtype, tokens.device),
        (embeddings.shape, embeddings.dtype, embeddings.device),
        (sentence_embeddings.shape, sentence_embeddings.dtype, sentence_embeddings.device)
    ]


token_ids = [
    [101, 205, 308],
    [101, 402, 509]
]
token_embeddings = [
    [[1, 2], [3, 4], [5, 6]],
    [[7, 8], [9, 10], [11, 12]]
]
result = prepare_batch(token_ids, token_embeddings)
print(json.dumps(result, indent=4, default=str))