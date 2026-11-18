"""
Evaluation script for MiniLLaMA.
Calculates Validation Loss, Perplexity, and Next-character Accuracy.
"""

import argparse
import math
import os
from typing import Dict, Any, Tuple
import torch
import torch.nn.functional as F

from config import MiniLLaMAConfig
from model import MiniLLM
from tokenizer import CharTokenizer
from checkpoint import load_checkpoint


def get_data_splits(data_path: str = "shakespeare.txt", split_ratio: float = 0.9):
    if not os.path.exists(data_path):
        # Try local or parent directory
        alt_path = os.path.join(os.path.dirname(__file__), data_path)
        if os.path.exists(alt_path):
            data_path = alt_path
        else:
            raise FileNotFoundError(f"Dataset not found at {data_path}")

    with open(data_path, "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    n = int(split_ratio * len(data))
    train_data = data[:n]
    val_data = data[n:]
    return train_data, val_data, tokenizer


def get_batch(data: torch.Tensor, batch_size: int, context_len: int, device: str = "cpu"):
    ix = torch.randint(len(data) - context_len, (batch_size,))
    x = torch.stack([data[i : i + context_len] for i in ix]).to(device)
    y = torch.stack([data[i + 1 : i + context_len + 1] for i in ix]).to(device)
    return x, y


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    val_data: torch.Tensor,
    batch_size: int = 64,
    context_len: int = 256,
    eval_steps: int = 50,
    device: str = "cpu",
    seed: int = 1337,
) -> Dict[str, float]:
    """
    Evaluate validation loss, perplexity, and next-character accuracy.
    """
    model.eval()
    rng = torch.Generator().manual_seed(seed)

    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    for _ in range(eval_steps):
        # Reproducible batch sampling
        ix = torch.randint(
            len(val_data) - context_len, (batch_size,), generator=rng
        )
        x = torch.stack([val_data[i : i + context_len] for i in ix]).to(device)
        y = torch.stack([val_data[i + 1 : i + context_len + 1] for i in ix]).to(device)

        logits, loss = model(x, y)
        total_loss += loss.item()

        preds = torch.argmax(logits, dim=-1)
        total_correct += (preds == y).sum().item()
        total_tokens += y.numel()

    avg_loss = total_loss / eval_steps
    perplexity = math.exp(avg_loss)
    accuracy = (total_correct / total_tokens) * 100.0

    return {
        "val_loss": avg_loss,
        "perplexity": perplexity,
        "accuracy": accuracy,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate MiniLLaMA model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="MiniLLaMA_best.pt",
        help="Path to checkpoint",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="shakespeare.txt",
        help="Path to Tiny Shakespeare dataset",
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--context_len", type=int, default=256)
    parser.add_argument("--eval_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="'cpu', 'mps', 'cuda', or 'auto'",
    )
    args = parser.parse_args()

    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device

    print(f"Loading data from: {args.data_path}")
    _, val_data, _ = get_data_splits(args.data_path)

    # Initialize model with default config
    cfg = MiniLLaMAConfig()
    model = MiniLLM(**cfg.model_dict())

    print(f"Loading checkpoint from: {args.checkpoint}")
    ckpt_info = load_checkpoint(args.checkpoint, model=model, device=device)
    model.to(device)

    print(f"Running evaluation ({args.eval_steps} steps, batch_size={args.batch_size}, seed={args.seed})...")
    results = evaluate_model(
        model=model,
        val_data=val_data,
        batch_size=args.batch_size,
        context_len=args.context_len,
        eval_steps=args.eval_steps,
        device=device,
        seed=args.seed,
    )

    print("\n" + "=" * 40)
    print("Evaluation Results")
    print("=" * 40)
    print(f"Validation Loss: {results['val_loss']:.4f}")
    print(f"Perplexity: {results['perplexity']:.2f}")
    print(f"Next-character Accuracy: {results['accuracy']:.2f}%")
    print("=" * 40)


if __name__ == "__main__":
    main()
