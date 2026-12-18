import os
import gc
import argparse
import torch

import gpt2_train_clean as training
import hellaswag


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default=os.path.join(
            os.path.dirname(__file__),
            "checkpoints",
            "checkpoint_00000500.pt",
        ),
    )
    args = parser.parse_args()

    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}"
        )

    device = get_device()
    training.use_flash = device.type == "cuda"

    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")

    print("\nLoading checkpoint...")

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )

    if checkpoint.get("version") != 2:
        raise ValueError("Unsupported checkpoint version")

    print(f"Training step: {checkpoint['step']}")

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

    model = model.to(device)
    model.eval()

    print("\nModel loaded successfully.")
    print("\nStarting FULL HellaSwag validation evaluation...")
    print("This evaluates every example in the validation split.\n")

    results = hellaswag.evaluate(
        model,
        split="val",
        device=device,
        max_examples=None,
        distributed=False,
        rank=0,
        world_size=1,
    )

    print("\nHellaSwag Results")
    print(f"Correct:  {results['correct']}")
    print(f"Total:    {results['total']}")
    print(f"Accuracy: {results['accuracy'] * 100:.2f}%")


if __name__ == "__main__":
    main()
