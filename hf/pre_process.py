from datasets import Dataset
from transformers import AutoTokenizer

def preprocess_dataset(
    dataset: Dataset,
    tokenizer,
    max_length: int,
    batch_size: int = 2
) -> Dataset:
    return  dataset.map(
            lambda row : tokenizer(
                row["text"], padding='max_length', return_tensors="pt", 
                truncation='longest_first', max_length=max_length,
            ),
            batched=True,
            batch_size=batch_size
        )

dataset = Dataset.from_dict({
    "text": [
        "有給休暇とは何ですか？",
        "残業とは何ですか？",
        "休日出勤とは何ですか？",
        "代休とは何ですか？"
    ]
})
tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
tokenizer.pad_token = tokenizer.eos_token
result = preprocess_dataset(
    dataset, tokenizer, max_length=32
)

print(result)
# Dataset({
#     features: ['text', 'input_ids', 'attention_mask'],
#     num_rows: 4
# })
print(result.shape) # (4, 3)
print(len(result[0]["input_ids"])) # 32
print(len(result[0]["attention_mask"])) # 32