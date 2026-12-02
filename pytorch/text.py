import torch
from json import dumps
from transformers import AutoTokenizer

# tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
# ids = tokenizer.encode("Hello world", add_special_tokens=False)
# print(ids, type(ids), len(ids))

def analyze_text(text):
    # 指定したモデルに対応するtokenizerを持ち込む
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    token_ids = tokenizer.encode(text)
    ts = torch.tensor(token_ids, dtype=torch.int64)
    token_count = len(ts)

    # 文字列をトークナイズ＝embedding次元は存在しない 
    return {
        "text": text,
        "tokens": tokenizer.tokenize(text),
        "token_ids": token_ids,
        "token_count": token_count,
        "shape": ts.shape,
        "dtype": ts.type,
        "decoded_text": tokenizer.decode(ts, skip_special_tokens=True)
    }

result = analyze_text("東京は日本の首都です")
print(dumps(result, indent=4, default=str, ensure_ascii=False))