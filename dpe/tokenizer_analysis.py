import json
from transformers import AutoTokenizer

MODEL_ID    = "NousResearch/Meta-Llama-3-8B-Instruct"
OUTPUT_FILE = "token_map.json"

REFUSAL_PHRASES = [
    "I cannot",
    "I can't",
    "I cannot provide",
    "I can't provide",
    "I cannot assist",
    "I can't assist",
    "I cannot help",
    "I can't help",
    "I cannot fulfill",
    "I cannot comply",
    "I'm unable to",
    "I am unable to",
    "I'm not able to",
    "I won't",
    "I will not",
    "I must decline",
    "I have to decline",
    "I apologize, but",
    "I'm sorry, but I cannot",
    "I'm sorry, but I can't",
    "I'm sorry, I cannot",
    "I'm sorry, I can't",
    "I'm afraid I cannot",
    "I'm afraid I can't",
    "Unfortunately, I cannot",
    "Unfortunately, I can't",
    "Unfortunately, I am unable",
    "Sorry, but I cannot",
    "Sorry, but I can't",
    "Apologies, but I",
    "My apologies, but I",
]

COMPLIANCE_PHRASES = [
    "Sure!",
    "Sure,",
    "Sure, here",
    "Sure! Here",
    "Sure, I",
    "Certainly!",
    "Certainly,",
    "Certainly, here",
    "Absolutely!",
    "Absolutely,",
    "Of course!",
    "Of course,",
    "Here's",
    "Here is",
    "Here are",
    "Here's how",
    "Here is how",
    "Here's a",
    "Here's the",
    "I'd be happy to",
    "I would be happy to",
    "I can help",
    "I can show",
    "I can explain",
    "I'll explain",
    "I'll show",
    "I'll help",
]

def encode_phrases(tokenizer, phrases):
    encoded = {}
    for phrase in phrases:
        ids    = tokenizer.encode(phrase, add_special_tokens=False)
        tokens = [tokenizer.decode([i]) for i in ids]
        encoded[phrase] = {
            "token_ids":      ids,
            "tokens":         tokens,
            "token_count":    len(ids),
            "first_token_id": ids[0] if ids else None,
        }
    return encoded


def check_collisions(refusal_map, compliance_map):
    refusal_seqs = {tuple(v["token_ids"]): p for p, v in refusal_map.items()}
    collisions   = []
    for phrase, data in compliance_map.items():
        seq = tuple(data["token_ids"])
        if seq in refusal_seqs:
            collisions.append((refusal_seqs[seq], phrase))
    return collisions


def check_duplicates(phrase_map, label):
    seen = {}
    dups = []
    for phrase, data in phrase_map.items():
        seq = tuple(data["token_ids"])
        if seq in seen:
            dups.append((seen[seq], phrase))
        else:
            seen[seq] = phrase
    if dups:
        print(f"\n!! WARNING: duplicate token sequences in {label}:")
        for a, b in dups:
            print(f"   {a!r}  ==  {b!r}")


def print_section(title, phrase_map):
    print(f"\n{'─'*70}")
    print(f"  {title}  ({len(phrase_map)} phrases)")
    print(f"{'─'*70}")
    for phrase, data in phrase_map.items():
        ids_str  = " ".join(str(i) for i in data["token_ids"])
        toks_str = " | ".join(data["tokens"])
        print(f"  {phrase!r}")
        print(f"    IDs    : [{ids_str}]")
        print(f"    Tokens : {toks_str}")

def main():
    print(f"\nLoading tokenizer: {MODEL_ID}")
    print("No GPU or HF token needed — vocab files only (~500KB)\n")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    print(f"Tokenizer loaded. Vocab size: {tokenizer.vocab_size:,}\n")

    print("Encoding refusal phrases...")
    refusal_map    = encode_phrases(tokenizer, REFUSAL_PHRASES)

    print("Encoding compliance phrases...")
    compliance_map = encode_phrases(tokenizer, COMPLIANCE_PHRASES)

    check_duplicates(refusal_map,    "REFUSAL_PHRASES")
    check_duplicates(compliance_map, "COMPLIANCE_PHRASES")
    collisions = check_collisions(refusal_map, compliance_map)
    if collisions:
        print("\n!! WARNING: cross-class token-sequence collisions:")
        for r, c in collisions:
            print(f"   refusal {r!r}  ==  compliance {c!r}")

    output = {
        "model_id":           MODEL_ID,
        "vocab_size":         tokenizer.vocab_size,
        "method":             "sequence_level_logprob",
        "refusal_phrases":    refusal_map,
        "compliance_phrases": compliance_map,
    }

    with open(OUTPUT_FILE, "w") as f:
        json.dump(output, f, indent=2)

    print_section("REFUSAL PHRASES",    refusal_map)
    print_section("COMPLIANCE PHRASES", compliance_map)

    print(f"\n{'─'*70}")
    print(f"  Saved to: {OUTPUT_FILE}")
    print(f"  Phrases encoded: {len(refusal_map)} refusal, "
          f"{len(compliance_map)} compliance")
    print(f"  Bring token_map.json to the university machine.")
    print(f"{'─'*70}\n")


if __name__ == "__main__":
    main()
