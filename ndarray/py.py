import numpy as np
# arr = np.array([[10,20],[30,40]])
# print(arr, type(arr))
# print(arr.shape, arr.ndim, arr.size)

# {
#     "batch_size": 3,
#     "sequence_length": 4,
#     "total_tokens": 12
# }
def analyze_batch(token_ids):
    result = {
        "batch_size" : 0, "sequence_length" : 0, "total_tokens": 0
    }

    arr = np.array(token_ids)
    # for el in arr:
    #     result["batch_size"] += 1
    #     result["sequence_length"] = el.size
    #     result["total_tokens"] += el.size

    print(arr.shape)
    print(type(arr.shape))
    result["batch_size"] = arr.shape[0]
    result["sequence_length"] = arr.shape[1]
    result["total_tokens"] = arr.size

    return result

tokens = [
    [101, 205, 310, 102],
    [101, 420, 530, 102],
    [101, 710, 820, 102]
]
print(analyze_batch(tokens))