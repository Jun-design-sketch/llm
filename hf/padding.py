from transformers import AutoTokenizer
from transformers import BatchEncoding

tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
tokenizer.pad_token = tokenizer.eos_token

def tokenize_with_padding(
    texts: list[str],
    tokenizer
) -> BatchEncoding:
    return tokenizer(texts, padding=True, return_tensors="pt")

texts = [
    "Hello",
    "Hello world",
    "Hello world, how are you?"
]
result = tokenize_with_padding(texts, tokenizer)

print(tokenizer.pad_token_id)

print(result["input_ids"])
print(result["attention_mask"])
print(result["input_ids"].shape)
print(result["attention_mask"].shape)

# DictなBatchEncodingにtensorを格納している
print(type(result))
print(type(result["input_ids"]))