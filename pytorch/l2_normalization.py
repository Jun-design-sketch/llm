# Normalization: 正規化。指定された基準に合わせてデータを変換する
# ・何を基準に正規化するのか
# ・変わる情報は何か
# ・保持される情報は何か

# Lp Norm:
# ベクトルの各成分の絶対値をp乗し、
# その総和を1/p乗することでベクトルの大きさを求める

# L2 Normalization:
# 各成分をL2 Normで割ること。ベクトルの方向を維持したまま、大きさが1に統一される（大きさの正規化）
# 2次元の場合、正規化されたベクトルの終点は単位円上に位置する
# 例：ベクトル(3, 4)のL2 Normは5。各成分を5で割ると(0.6, 0.8)になる。sqrt(0.6^2 + 0.8^2) = 1

# なぜコサイン類似度を計算しやすくなるのか？
# コサイン類似度 = 内積 / (ベクトルaの大きさ * ベクトルbの大きさ)
# L2正規化によって両ベクトルの大きさが1になるため、
# 分母が1となり、内積だけでコサイン類似度を求められる。

# 内積（Dot Product）：
# 2つのベクトルの対応する成分同士を掛け合わせ、その総和を求める演算
# なので、内積にはベクトルの大きさと方向の関係が反映
import torch

# x = torch.tensor([4.0, 9.0, 16.0])
# y = torch.sqrt(x)
# print(y)
# print(y.shape, y.dtype)

def normalize_embeddings(sentence_embeddings: torch.Tensor) -> torch.Tensor:
    vec_len = torch.sum(
        sentence_embeddings * sentence_embeddings, dim=1
        ).sqrt().unsqueeze(-1)
    normalized = sentence_embeddings / vec_len
    return normalized

if __name__ == "__main__":
    sentence_embeddings = torch.tensor([
        [3.0, 4.0],
        [0.0, 5.0],
        [8.0, 6.0],
        [-3.0, 4.0]
    ])
    result = normalize_embeddings(sentence_embeddings)
    print(result)
    print(result.shape)