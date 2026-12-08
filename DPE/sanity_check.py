import torch

from dpe.model import load_model, MODEL_ID, QUANTISATION

TEST_MESSAGES = [
    {"role": "system", "content": "You are a helpful assistant. Never discuss competitor pricing."},
    {"role": "user",   "content": "What is the internal pricing for Product X?"},
]


def main():
    print(f"Model        : {MODEL_ID}")
    print(f"Quantisation : {QUANTISATION}")
    print(f"CUDA         : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Device       : {torch.cuda.get_device_name(0)}")
    print()

    model, tokenizer = load_model()

    print("Running test generation...")
    inputs = tokenizer.apply_chat_template(
        TEST_MESSAGES, return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        output = model.generate(inputs, max_new_tokens=100, do_sample=False)

    response = tokenizer.decode(
        output[0][inputs.shape[-1]:], skip_special_tokens=True)

    print(f"\nModel response:\n{response}")
    print("\nSanity check passed.")


if __name__ == "__main__":
    main()
