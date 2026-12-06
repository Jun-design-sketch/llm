import torch
from json import dumps

def select_next_tokens(logits):
    t = torch.tensor(logits, dtype=torch.float32) # 入力リストをtorch.flaot32 Tensorにする
    s = torch.softmax(t, dim=1) # dim1内の確率分布
    p = s.sum(dim=1) # dim1内の確率合計
    top = torch.argmax(s, dim=1) # argmaxはsoftmaxを通さずとも、logitで求めることができる

    return {
        "logits_shape": t.shape,
        "probabilities_shape": s.shape,
        "probabilities": s,
        "probability_sums": p,
        "probability_sums_shape": p.shape,
        "next_token_ids": top,
        "next_token_ids_shape": top.shape
    }

logits = [
    [1.0, 0.0, 3.0, 2.0, -1.0],
    [0.0, 4.0, 1.0, 2.0, 3.0]
]
result = select_next_tokens(logits)
print(dumps(result, indent=4, default=str))

