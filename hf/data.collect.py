from transformers import DataCollatorWithPadding, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
tokenizer.pad_token = tokenizer.eos_token
collator = DataCollatorWithPadding(tokenizer=tokenizer)
print(type(collator))
print(callable(collator))

def collate_batch(
    features: list[dict],
    tokenizer
) -> dict:
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    return collator(features=features)

features = [
    {"input_ids": [10, 20]},
    {"input_ids": [30, 40, 50, 60]},
    {"input_ids": [70, 80, 90]}
]
result = collate_batch(features, tokenizer)
print(result["input_ids"])
print(result["attention_mask"])
print(result["input_ids"].shape)
# tensor([[   10,    20, 50256, 50256],
#         [   30,    40,    50,    60],
#         [   70,    80,    90, 50256]])
# tensor([[1, 1, 0, 0],
#         [1, 1, 1, 1],
#         [1, 1, 1, 0]])
# torch.Size([3, 4])