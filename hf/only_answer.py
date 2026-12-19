from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# model loadingが重たいので関数の外におく
model_name = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()

def generate_answer_only(
    prompt: str,
    max_new_tokens: int
) -> str:
    inputs = tokenizer(prompt, return_tensors="pt") # str > token ids
    # print(inputs) # {'input ids': .. 'attention_mask': ..}
    input_token_count = inputs["input_ids"].shape[1]
    outputs = model.generate(**inputs, max_new_tokens=max_new_tokens) # input tokens > generated all tokens
    outputs_str = tokenizer.decode(outputs[0][input_token_count:], skip_special_tokens=True) # token ids > str
    return outputs_str

result = generate_answer_only(
    "The capital of Japan is",
    max_new_tokens=10
)
print(result)
print(type(result))