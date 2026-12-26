from datasets import Dataset
from transformers import AutoTokenizer

def tokenize_dataset(
    dataset: Dataset,
    tokenizer
) -> Dataset:
    return dataset.map(lambda row: tokenizer(row["text"]))

dataset = Dataset.from_dict({
    "text": [
        "### Question\n有給休暇とは何ですか？\n### Answer\n給与が支払われる休暇です。",
        "### Question\n残業とは何ですか？\n### Answer\n所定労働時間を超える労働です。"
    ]
})

tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
# print(tokenizer("test"))
result = tokenize_dataset(dataset, tokenizer)
print(result)
print(result[0])