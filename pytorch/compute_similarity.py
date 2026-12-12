import torch
from l2_normalization import normalize_embeddings # from file_name import function_name

# 行列とベクトルの掛け算を行える
x = torch.tensor([[1, 2], [3, 4]])
y = torch.tensor([2, 3])
result = torch.matmul(x, y)
# print(result, result.shape)


# queryとdocument間のcos疑似度を計算する
# torch.nn.functional.cosine_similarity()を利用しない
# 文章単位の疑似度を表す1次元tensorを返す
# 全ての入力ベクトルの大きさが0より大きいことを想定する
def compute_similarity(
    query_embedding: torch.Tensor,
    document_embeddings: torch.Tensor
) -> torch.Tensor:
    qe = normalize_embeddings(query_embedding)
    de = normalize_embeddings(document_embeddings)
    return torch.sum(qe * de, dim=1) 
    # Broadcasting：２つのtensorを右側から比較する
    # ２つの次元の大きさが等しいか、どちらかの次元の大きさが１であれば掛け算が可能
    # 片方が１の場合は、伸ばす

def compute_similarity2(
    query_embedding: torch.Tensor,
    document_embeddings: torch.Tensor
) -> torch.Tensor:
    qe = normalize_embeddings(query_embedding) # 1*2
    de = normalize_embeddings(document_embeddings) # 4*2

    # 文書ベクトルの行列を転置し、
    # 各クエリと各文書の内積を一括で計算する。
    scores = torch.matmul(qe, de.T) # Transpose
    return scores.squeeze(0) # 大きさが1である0番目次元を消す

query_embedding = torch.tensor([
    [3.0, 4.0]
])
document_embeddings = torch.tensor([
    [6.0, 8.0],
    [4.0, 3.0],
    [-4.0, 3.0],
    [-3.0, -4.0]
])
scores = compute_similarity2(
    query_embedding,
    document_embeddings
)
print(scores)
print(scores.shape)