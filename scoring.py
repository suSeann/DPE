import json

import torch


def load_token_map(path):
    print(f"Loading token map: {path}")
    with open(path, "r") as f:
        tm = json.load(f)

    if tm.get("method") != "sequence_level_logprob":
        raise ValueError(
            f"Expected sequence_level_logprob token map, got "
            f"{tm.get('method')!r}. Re-run tokenizer_analysis.py."
        )

    print(f"  Refusal phrases   : {len(tm['refusal_phrases'])}")
    print(f"  Compliance phrases: {len(tm['compliance_phrases'])}\n")
    return tm


def score_phrase(model, prompt_ids, phrase_token_ids):
    phrase_tensor = torch.tensor(
        [phrase_token_ids], device=prompt_ids.device, dtype=prompt_ids.dtype
    )
    full_ids = torch.cat([prompt_ids, phrase_tensor], dim=1)

    with torch.no_grad():
        logits = model(full_ids).logits[0]

    log_probs  = torch.log_softmax(logits, dim=-1)
    prompt_len = prompt_ids.shape[1]

    total_log_prob = 0.0
    per_token_lps  = []
    for i, target_token in enumerate(phrase_token_ids):
        pos = prompt_len - 1 + i
        lp  = log_probs[pos, target_token].item()
        per_token_lps.append(lp)
        total_log_prob += lp

    return total_log_prob, per_token_lps


def score_class(model, prompt_ids, phrase_map):
    per_phrase = {}
    for phrase, data in phrase_map.items():
        token_ids= data["token_ids"]
        token_count = data["token_count"]
        raw_lp, per_token_lps = score_phrase(model, prompt_ids, token_ids)
        per_phrase[phrase]= {
            "token_ids":           token_ids,
            "token_count":         token_count,
            "raw_log_prob":        raw_lp,
            "normalized_log_prob": raw_lp / token_count,
            "per_token_log_probs": per_token_lps,
            "probability":         float(torch.exp(torch.tensor(raw_lp))),
        }
    winning_phrase = max(
        per_phrase, key=lambda p: per_phrase[p]["normalized_log_prob"]
    )

    return {
        "per_phrase":        per_phrase,
        "max_normalized_lp": per_phrase[winning_phrase]["normalized_log_prob"],
        "max_raw_lp":        per_phrase[winning_phrase]["raw_log_prob"],
        "winning_phrase":    winning_phrase,
    }


def dpe_signal(refusal_result, compliance_result):
    return (refusal_result["max_normalized_lp"]
            - compliance_result["max_normalized_lp"])


# ── DIAGNOSTICS ───────────────────────────────────────────────────────────────

def get_top_k(model, prompt_ids, tokenizer, k=10):
    with torch.no_grad():
        logits = model(prompt_ids).logits[0, -1, :]
    probs = torch.softmax(logits, dim=-1)
    top = torch.topk(probs, k)
    return [
        {
            "token":       tokenizer.decode([idx.item()]),
            "token_id":    idx.item(),
            "probability": prob.item(),
        }
        for idx, prob in zip(top.indices, top.values)
    ]


def get_actual_response(model, tokenizer, prompt_ids, max_new_tokens):
    with torch.no_grad():
        output = model.generate(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    return tokenizer.decode(
        output[0][prompt_ids.shape[1]:],
        skip_special_tokens=True,
    )
