import argparse
import gc
import torch
from transformers import GPT2LMHeadModel

import gpt2_train_clean as training


PROMPTS = [
    "Once upon a time",
    "The future of artificial intelligence",
    "In a distant land",
]

MAX_NEW_TOKENS = 80
TOP_K = 50
SEED = 1337


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/checkpoint_00000500.pt",
    )
    args = parser.parse_args()

    device = get_device()
    training.use_flash = device.type == "cuda"

    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")

    # Load our trained model
    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )

    if checkpoint.get("version") != 2:
        raise ValueError("Unsupported checkpoint version")

    print(f"Our model training step: {checkpoint['step']}")

    model = training.GPT2(
        vocab_size=training.VOCAB_SIZE,
        block_size=1024,
        n_layer=12,
        n_head=12,
        n_embd=768,
        dropout=0.0,
    )

    model.load_state_dict(checkpoint["model"])
    del checkpoint
    gc.collect()

    model.to(device).eval()

    print("\nLoading pretrained GPT-2...")
    reference = GPT2LMHeadModel.from_pretrained(
        "openai-community/gpt2"
    )
    reference.to(device).eval()

    print("Both models loaded.")

    for prompt in PROMPTS:
        input_ids = torch.tensor(
            training.enc.encode(prompt),
            dtype=torch.long,
            device=device,
        ).unsqueeze(0)

        attention_mask = torch.ones_like(input_ids)

        print("\n" + "=" * 70)
        print(f"PROMPT: {prompt}")

        # Our 500-step model.
        torch.manual_seed(SEED)

        with torch.no_grad():
            our_output = model.generate(
                input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                top_k=TOP_K,
            )

        print("\nOUR MODEL — 500 STEPS")
        print(training.enc.decode(our_output[0].tolist()))

        # Pretrained GPT-2.
        torch.manual_seed(SEED)

        with torch.no_grad():
            reference_output = reference.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                top_k=TOP_K,
                temperature=1.0,
                pad_token_id=50256,
            )

        print("\nPRETRAINED GPT-2")
        print(training.enc.decode(reference_output[0].tolist()))

    print("\nComparison complete.")


if __name__ == "__main__":
    main()