from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()

def generate_with_temperature(
    prompt: str,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int = 50
) -> str:
    if temperature < 0:
        raise ValueError()
    inputs = tokenizer(prompt, return_tensors="pt") # str > token ids
    # print(inputs) # {'input ids': .. 'attention_mask': ..}
    input_token_count = inputs["input_ids"].shape[1]
    # sampling+temperature
    outputs = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_k=top_k
    ) # input tokens > generated all tokens
    outputs_str = tokenizer.decode(outputs[0][input_token_count:], skip_special_tokens=True) # token ids > str
    return outputs_str

# temperature
prompt = "Artificial intelligence is"
for t in [0.2, 1.0, 1.8]:
    result = generate_with_temperature(
        prompt,
        max_new_tokens=20,
        temperature=t
    )
    print(f"Temperature: {t}")
    print(result)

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