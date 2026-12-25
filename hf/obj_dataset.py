from datasets import Dataset
from instruction_dataset import format_training_data

def build_training_dataset(
    records: list[dict]
) -> Dataset:
    return Dataset.from_dict({"text" : format_training_data(records)})

records2 = [
    {
        "question": "有給休暇とは何ですか？",
        "answer": "給与が支払われる休暇です。"
    },
    {
        "question": "残業とは何ですか？",
        "answer": "所定労働時間を超える労働です。"
    },
    {
        "question": "  ",
        "answer": "回答なし"
    },
    {
        "question": "休暇とは何ですか？"
    }
]

dataset = build_training_dataset(records2)
print(dataset)
print(dataset[0]["text"])