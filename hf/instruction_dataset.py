from json import dumps

# print("" is None)      # False
# print("" is not None)  # True

def format_training_data(
    records: list[dict]
) -> list[str]:
    return [
        "### Question\n" + record.get("question", "").strip() + "\n### Answer\n" + record.get("answer", "").strip() 
        for record in records 
        if record.get("question", "").strip() and record.get("answer", "").strip()
    ]

records = [
    {
        "question": "有給休暇とは何ですか？",
        "answer": "給与が支払われる休暇です。"
    },
    {
        "question": "残業とは何ですか？",
        "answer": "所定労働時間を超える労働です。"
    },
    {
        "question": "",
        "answer": "回答なし"
    }
]

# print(
#     dumps(
#         format_training_data(records),
#         indent=4, default=str, ensure_ascii=False
#     )
# )
# [
#     "### Question\n有給休暇とは何ですか？\n### Answer\n給与が支払われる休暇です。",
#     "### Question\n残業とは何ですか？\n### Answer\n所定労働時間を超える労働です。"
# ]
