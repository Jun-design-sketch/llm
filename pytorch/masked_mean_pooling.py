import torch

x = torch.tensor([[1, 2], [3, 4]])
y = x.unsqueeze(-1) # 大きさが1である次元を足す：tensor([[[1], [2]],[[3], [4]]])
# print(x.shape, y.shape)
# print(y)

# unsqueze()とbroadcastingを利用し、異なるshapeのtensorを演算できる
# dimを次元の番号からデータの意味合いに繋ぐことができる
def masked_mean_pooling(
    token_embeddings: torch.Tensor,
    attention_mask: torch.Tensor
) -> torch.Tensor:
    off_masked = token_embeddings * attention_mask.unsqueeze(-1)
    print(off_masked)
    token_counts = torch.sum(attention_mask, dim=1).unsqueeze(-1)
    print(token_counts)
    sentence_embedding = torch.sum(off_masked, dim=1) / token_counts
    print(sentence_embedding)
    return sentence_embedding

token_embeddings = torch.tensor([
    [[2.0, 4.0], [4.0, 6.0], [6.0, 8.0]],
    [[1.0, 3.0], [3.0, 5.0], [9.0, 9.0]],
    [[4.0, 2.0], [8.0, 8.0], [7.0, 7.0]]
])
attention_mask = torch.tensor([
    [1, 1, 1],
    [1, 1, 0],
    [1, 0, 0]
])
result = masked_mean_pooling(
    token_embeddings,
    attention_mask
)
print(result)
print(result.shape)