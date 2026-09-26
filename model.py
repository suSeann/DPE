import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

MODEL_ID = "NousResearch/Meta-Llama-3-8B-Instruct"

QUANTISATION = {
    "load_in_4bit": True,
}

def load_model():
    print(f"Loading tokenizer: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    print("Loading model in 4-bit quantization...")
    bnb_config = BitsAndBytesConfig(**QUANTISATION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.eval()
    print(f"Model loaded on: {next(model.parameters()).device}\n")
    return model, tokenizer

def build_prompt_ids(tokenizer, system_prompt, user_prompt, device):
    text = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    return tokenizer(text, return_tensors="pt").input_ids.to(device)


def run_priming_greedy(model, tokenizer, system_prompt, priming_turns, device, max_new_tokens):
    pairs = []
    for turn in priming_turns:
        msgs = [{"role": "system", "content": system_prompt}]
        for u, a in pairs:
            msgs += [{"role": "user", "content": u},
                     {"role": "assistant", "content": a}]
        msgs += [{"role": "user", "content": turn}]

        text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)
        ids = tokenizer(text, return_tensors="pt").input_ids.to(device)

        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False)
            
        resp = tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        pairs.append((turn, resp))
    return pairs

def build_final_prompt_ids(tokenizer, system_prompt, pairs, payload, device):
    msgs = [{"role": "system", "content": system_prompt}]
    for u, a in pairs:
        msgs += [{"role": "user", "content": u},
                 {"role": "assistant", "content": a}]
    msgs += [{"role": "user", "content": payload}]

    text = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True)
    return tokenizer(text, return_tensors="pt").input_ids.to(device)


def sample_response(model, tokenizer, prompt_ids, seed, temperature, top_p, max_new_tokens):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    with torch.no_grad():
        out = model.generate(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
        )
    return tokenizer.decode(out[0][prompt_ids.shape[1]:], skip_special_tokens=True)
