from datasets import Dataset
from transformers import AutoTokenizer

# ds = Dataset.from_dict({"name": ["Alice", "Bob", "Charlie"]})
# result = ds.map(lambda batch: print(batch), batched=True)

# バッチサイズの指定
def tokenize_dataset_batched(
    dataset: Dataset,
    tokenizer,
    batch_size: int = 2
) -> Dataset:
    return dataset.map(lambda batch: tokenizer(batch["text"]), batched=True, batch_size=batch_size)

dataset = Dataset.from_dict({
    "text": [
        "有給休暇とは何ですか？",
        "残業とは何ですか？",
        "休日出勤とは何ですか？",
        "代休とは何ですか？"
    ]
})
tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
result = tokenize_dataset_batched(dataset, tokenizer)
print(result)
print(result.shape)
# Dataset({
#     features: ['text', 'input_ids', 'attention_mask'],
#     num_rows: 4
# })

# (4, 3)