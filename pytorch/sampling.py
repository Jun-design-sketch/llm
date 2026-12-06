import torch
from json import dumps

weights = torch.tensor([0.1, 0.7, 0.2])
result = torch.multinomial(weights, num_samples=1)
print(result, type(result), result.shape, result.dtype)
# temperature = softmax前に、logitsの値分布を調整する
# sampling = 確率に沿ってトークンを選択する

def sample_next_tokens(logits, temperature=1.0):
    if(temperature <= 0):
        raise ValueError()

    tensored = torch.tensor(logits, dtype=torch.float32)
    temperature_tensored = tensored / temperature
    probs = torch.softmax(temperature_tensored, dim=1)
    probs_sum = torch.sum(probs, dim=1)
    sampled_index = torch.multinomial(probs, num_samples=1)

    return {
        "logits_shape":  tensored.shape,
        "scaled_logits": temperature_tensored,
        "probabilities": probs,
        "probabilities_shape": probs.shape,
        "probability_sums": probs_sum,
        "probability_sums_shape": probs_sum.shape,
        "next_token_ids": sampled_index,
        "next_token_ids_shape": sampled_index.shape
    }


logits = [
    [3.0, 2.0, 1.0, 0.0],
    [0.0, 1.0, 2.0, 3.0]
]
result = sample_next_tokens(logits, temperature=0.5)
print(dumps(result, indent=4, default=str))