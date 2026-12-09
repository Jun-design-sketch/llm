import torch

x = torch.tensor([10, 20, 30])
result = x > 15
print(result, result.dtype, result.shape) # 比較演算もtorch全量にかかる
print(result.long())

# Tensorのshapeを揃えるためにPaddingを追加する。
# Attention Maskは、どの位置のトークンを
# Attentionの参照対象とするかをモデルに示す。
def create_attention_mask(
        input_ids: torch.Tensor, pad_token_id: int
        ) -> dict:
    # tensorは比較演算もベクトル化できる
    result = input_ids != pad_token_id # is(オブジェクトの比較) ==(値)
    attention_mask = result.to(torch.long)
    token_counts = torch.sum(result, dim=1)
    mask_shape = attention_mask.shape
    return {
        "attention_mask" : attention_mask,
        "token_counts" : token_counts,
        "mask_shape" : mask_shape
    }

input_ids = torch.tensor([
    [101, 25, 32, 102],
    [101, 42, 102, 0],
    [101, 102, 0, 0]
])
result = create_attention_mask(
    input_ids,
    pad_token_id=0
)
for key, value in result.items():
    print(key, ":", value)