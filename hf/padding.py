from transformers import AutoTokenizer
from transformers import BatchEncoding

# tok = AutoTokenizer.from_pretrained("bert-base-uncased")
# result = tok(["Hello", "Hello world"], padding=True)
# print(result)

def tokenize_with_padding(
    texts: list[str],
    tokenizer
) -> BatchEncoding:
    pass

tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
tokenizer.pad_token = tokenizer.eos_token

texts = [
    "Hello",
    "Hello world",
    "Hello world, how are you?"
]