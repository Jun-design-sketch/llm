import numpy as np

def restore_embeddings(
        values, batch_size,
        sequence_length, embedding_dim
    ):
    arr = np.array(values).reshape(batch_size, sequence_length, embedding_dim)
    print(arr)
    return {
        "embedding_shape" : arr.shape,
        "sentence_embeddings" : arr.mean(axis=1)
    }

values = [
    1.0, 2.0,
    3.0, 4.0,
    5.0, 6.0,
    7.0, 8.0,
    9.0, 10.0,
    11.0, 12.0
]

result = restore_embeddings(values, 2, 3, 2)
print(result)
# {
#     "embedding_shape": (2, 3, 2),
#     "sentence_embeddings": array([
#         [3., 4.],
#         [9., 10.]
#     ])
# }