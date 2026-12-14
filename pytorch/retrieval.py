import torch
from json import dumps
from compute_similarity import compute_similarity2

def retrieve_documents(
    query_embedding: torch.Tensor,
    document_embeddings: torch.Tensor,
    documents: list[str],
    k: int
) -> list[dict]:
    scores = compute_similarity2(
        query_embedding,
        document_embeddings
    )
    rank = torch.topk(scores, k=k)
    answer = []
    for index in rank.indices:
        answer.append({
            "index": index.item(),
            "document": documents[index],
            "score": round(scores[index].item(),4)
        })
    return answer

documents = [
    "東京の観光地",
    "Pythonの基本文法",
    "Javaの並行処理",
    "PyTorchのテンソル演算"
]
query_embedding = torch.tensor([
    [3.0, 4.0]
])
document_embeddings = torch.tensor([
    [5.0, 0.0],
    [4.0, 3.0],
    [-4.0, 3.0],
    [6.0, 8.0]
])
results = retrieve_documents(
    query_embedding,
    document_embeddings,
    documents,
    k=2
)
print(dumps(results, indent=4, default=str, ensure_ascii=False))