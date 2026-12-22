from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()

def generate_with_temperature(
    prompt: str,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: int = 1.0
) -> str:
    if temperature <= 0:
        raise ValueError("Invalid temperature")
    if top_k < 0:
        raise ValueError("Invalid top_k")
    if not 0 < top_p <= 1:
        raise ValueError("Invalid top_p")
    inputs = tokenizer(prompt, return_tensors="pt") # str > token ids
    # print(inputs) # {'input ids': .. 'attention_mask': ..}
    input_token_count = inputs["input_ids"].shape[1]
    # sampling+temperature
    outputs = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=True, 
        temperature=temperature, top_k=top_k, top_p=top_p
    ) # input tokens > generated all tokens
    outputs_str = tokenizer.decode(outputs[0][input_token_count:], skip_special_tokens=True) # token ids > str
    return outputs_str

# top_k
prompt = "Artificial intelligence is"
for k in [1, 10, 50]:
    result = generate_with_temperature(
        prompt,
        max_new_tokens=20,
        temperature=1.0,
        top_k=k
    )
    print(f"Top-k: {k}")
    print(result)

# top_p
prompt = "Artificial intelligence is"
for p in [0.1, 0.5, 0.8]:
    result = generate_with_temperature(
        prompt,
        max_new_tokens=20,
        temperature=1.0,
        top_p=p
    )
    print(f"Top-p: {p}")
    print(result)

# Temperature : 確率分布の調整
# Top-k, Top-p : 候補トークンの絞り込み
# Sampling : 確率に基づくトークンの選択