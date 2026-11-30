import torch
# ~= nd.array
# t = torch.tensor([[2., 4.], [6., 8.]]) 
# print(t, type(t), t.shape)

# nd.mean(axis=1)
# print(t.mean(dim=0))

def summarize_batch(
    values, batch_size, sequence_length, embedding_dim
):
    arr = torch.tensor(values).reshape(batch_size, sequence_length, embedding_dim)
    sentence_embedding = arr.mean(dim=1)
    return {
        "token_embeddings_shape" : arr.shape,
        "sentence_embeddings_shape" : sentence_embedding.shape,
        "sentence_embedding" : sentence_embedding
    }
# dim=1でmeanを取ることで、文内のトークン軸がなくなり、
# 各文を1つのembeddingベクトルで表現できる

values = [
    1., 2.,
    3., 4.,
    5., 6.,
    7., 8.,
    9., 10.,
    11., 12.
]
result = summarize_batch(values, 2, 3, 2)
print(result)
# {
#     "token_embeddings_shape": torch.Size([2, 3, 2]),
#     "sentence_embeddings_shape": torch.Size([2, 2]),
#     "sentence_embeddings": tensor([
#         [3., 4.],
#         [9., 10.]
#     ])
# }