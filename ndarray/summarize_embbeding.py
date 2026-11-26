import numpy as np

def summarize_embeddings(embeddings):
    arr = np.array(embeddings)
    return {
        "token_count" : arr.shape[0],
        "embedding_dim" : arr.shape[1],
        "sentence_embedding" : arr.mean(axis=0)
    }

embeddings = [
    [1.0, 2.0, 3.0, 4.0],
    [3.0, 4.0, 5.0, 6.0],
    [5.0, 6.0, 7.0, 8.0]
]

result = summarize_embeddings(embeddings)
print(result)
# {
#     "token_count": 3,
#     "embedding_dim": 4,
#     "sentence_embedding": array([3., 4., 5., 6.])
# }