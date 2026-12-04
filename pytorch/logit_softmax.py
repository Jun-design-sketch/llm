import torch
from json import dumps

x = torch.tensor([1.0, 3.0, 2.0])
y = torch.softmax(x, dim=0)
print(y, type(y), y.shape, y.sum())

def calculate_token_probabilities(logits):
    logit_tensor = torch.tensor(logits, dtype=torch.float32)
    logit_softmax = torch.softmax(logit_tensor, dim=1) 
    # dim1内の要素らが、トークン候補である == dim1内の確率分布の合計を1にする
    return {
        "logits_shape" : logit_tensor.shape,
        "probabilities_shape" : logit_softmax.shape,
        "probabilities" : logit_softmax,
        "probability_sums" : logit_softmax.sum(dim=1),
        "probability_sums_shape" : logit_softmax.sum(dim=1).shape
    }

# モデルが各トークンについて出力する正規化されていない点数
logits = [
    [2.0, 1.0, 0.0, -1.0],
    [0.0, 1.0, 2.0, 3.0]
]
result = calculate_token_probabilities(logits)
print(dumps(result, indent=4, default=str))