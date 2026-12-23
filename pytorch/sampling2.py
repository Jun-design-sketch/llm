import torch
from collections import Counter

def sample_token(
    logits: torch.Tensor,
    temperature: float = 1.0
) -> int:
    if temperature <= 0:
        raise ValueError("")

    # temperatureが小さければ、値間の距離が広がる
    probs = torch.softmax(logits/temperature, dim=0)
    result = torch.multinomial(probs, num_samples=1)
    return result.item()

logits = torch.tensor([1.0, 2.0, 3.0])
for t in [0.1, 1.0, 5.0]:
    results = [
        sample_token(logits, temperature=t)
        for _ in range(1000) # iは不要な時の慣例
    ]
    print(f"Temperature: {t}")
    print(Counter(results))