import torch
import json

# x = torch.tensor([10, 40, 20, 30])
# values, indices = torch.topk(x, k=2)
# print(values, indices)
# print(type(values), type(indices))
# print(values.shape, indices.shape)

def top_k_sampling(
    logits: torch.Tensor,
    k: int
) -> dict:
    top_k = torch.topk(logits, k)
    probs = torch.softmax(top_k.values, dim=0)
    sum = torch.sum(probs, dim=0)
    sample = torch.multinomial(probs, num_samples=1)
    return {
        "top_k" : top_k,
        "probs" : probs,
        "probs_sum" : sum,
        "sample" : sample,
        "original_index" : top_k.indices[sample].item()
    }

logits = torch.tensor([
    0.5, 3.0, 1.2, 2.5, 1.8
])
result = top_k_sampling(logits, k=3)
print(json.dumps(result, indent=4, default=str, ensure_ascii=False))

