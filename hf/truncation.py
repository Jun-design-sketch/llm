from transformers import AutoTokenizer, BatchEncoding

tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
tokenizer.pad_token = tokenizer.eos_token

# text = "I like studying Python every day."
# result = tokenizer(text, truncation=True, max_length=3)
# print(result["input_ids"])
# print(tokenizer.decode(result["input_ids"]))

def tokenize_fixed_length(
    texts: list[str],
    tokenizer,
    max_length: int
) -> BatchEncoding:
    return tokenizer(
        texts, padding='max_length', return_tensors="pt", 
        truncation='longest_first', max_length=max_length
    )

# padding=True -> shape == (batchSize, longestLength)
# padding=max_length -> shape == (batchSzie, max__length) 

texts = [
    "Hello",
    "I like Python",
    "I like studying Python every day."
]
result = tokenize_fixed_length(texts, tokenizer, 4)
print(result["input_ids"].shape)
print(result["attention_mask"].shape)
print(result["attention_mask"])
# torch.Size([3, 4])
# torch.Size([3, 4])
# tensor([[1, 0, 0, 0],
#         [1, 1, 1, 0],
#         [1, 1, 1, 1]])
