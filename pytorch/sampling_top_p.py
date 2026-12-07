import torch
import json

# sort
# x = torch.tensor([10, 40, 20, 30])
# values, indices = torch.sort(x, descending=True)
# print(values, indices)

# cumsum
# x = torch.tensor([10, 20, 30, 40])
# result = torch.cumsum(x, dim=0)
# print(result)
# print(type(result), result.shape)

def top_p_sampling(
    logits: torch.Tensor,
    p: float
) -> dict:
    probs = torch.softmax(logits, dim=0)
    probs_sorted = torch.sort(probs, descending=True)
    cumsum_probs = torch.cumsum(probs_sorted.values, dim=0)
    temp_cand = []
    for i, cumsum_prob in enumerate(cumsum_probs):
        temp_cand.append(i) # ただのn番目
        if cumsum_prob >= p:
            break

    cand_probs = probs_sorted.values[temp_cand]
    total = torch.sum(cand_probs)
    normalized_probs = cand_probs / total
    cand_indices = probs_sorted.indices[temp_cand] # sort前のindicesから引き抜く

    sampling = torch.multinomial(normalized_probs, num_samples=1) # 抽選
    original_index = cand_indices[sampling].item()

    return {
    "sorted_probs": probs_sorted,
    "sorted_indices": probs_sorted.indices,
    "cumulative_probs": cumsum_probs,
    "candidate_indices": cand_indices,
    "normalized_probs": normalized_probs,
    "probability_sum": torch.sum(normalized_probs),
    "original_index": original_index
    }

logits = torch.tensor([0.5, 3.0, 1.2, 2.5, 1.8])
result = top_p_sampling(logits, p=0.8)
print(json.dumps(result, indent=4, default=str))