import torch
from json import dumps

# Constructor: create an Embedding object
# with a trainable weight matrix (num_embeddings, embedding_dim)
# layer = torch.nn.Embedding(10, 4)

# Attribute: access the internal weight matrix
# print("layer_weight", layer.weight)
# print(layer.weight.shape)

# Callable object: retrieve rows by their indices
# result = layer(torch.tensor([1, 3]))
# print(result, result.shape, layer.weight.shape)

# print("layer() test")
# print(layer(torch.tensor(1)).shape) # torch.Size([4])
# print(layer(torch.tensor([1, 3])).shape) # torch.Size([2, 4])
# print(layer(torch.tensor([[1, 3], [2, 4]])).shape) # torch.Size([2, 2, 4])



def create_sentence_embeddings(
    token_ids, vocab_size, embedding_dim
):
    ts = torch.tensor(token_ids, dtype=torch.int64)
    embedding_layer = torch.nn.Embedding(vocab_size, embedding_dim)
    token_embed_vec = embedding_layer(ts)
    sentence_embed = token_embed_vec.mean(dim=1)

    return {
        "token_ids_shape": ts.shape,
        "embedding_weight_shape": embedding_layer.weight.shape,
        "token_embeddings_shape": token_embed_vec.shape,
        "sentence_embeddings_shape": sentence_embed.shape,
        "sentence_embeddings": sentence_embed
    }

token_ids = [
    [0, 1, 2],
    [2, 3, 4]
]
result = create_sentence_embeddings(
    token_ids, vocab_size=5, embedding_dim=3
)
print(dumps(result, indent=4, default=str, ensure_ascii=False))