"""
Loss, perplexity and next-character accuracy on held-out text.

The data is split by position: first 90% train, next 5% validation, last 5% test.
Validation picks the checkpoint during training. The test split is only for
scoring the finished model.
"""

import argparse
import math
import os
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from checkpoint import load_checkpoint
from config import BEST_CHECKPOINT, DATA_PATH, MiniLLaMAConfig
from model import MiniLLM
from tokenizer import CharTokenizer


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def get_data_splits(
    data_path: str = DATA_PATH,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, CharTokenizer]:
    """Returns (train, validation, test, tokenizer)."""
    if not os.path.exists(data_path):
        data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), data_path)
    with open(data_path, "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    a, b = int(0.90 * len(data)), int(0.95 * len(data))
    return data[:a], data[a:b], data[b:], tokenizer


def get_batch(data: torch.Tensor, batch_size: int, context_len: int, device: str = "cpu"):
    ix = torch.randint(len(data) - context_len, (batch_size,))
    x = torch.stack([data[i : i + context_len] for i in ix]).to(device)
    y = torch.stack([data[i + 1 : i + context_len + 1] for i in ix]).to(device)
    return x, y


@torch.no_grad()
def evaluate_split(
    model: torch.nn.Module,
    data: torch.Tensor,
    batch_size: int = 64,
    device: str = "cpu",
) -> Dict[str, float]:
    """
    Score a whole split once, in back-to-back windows. Nothing is sampled, so
    the same model always gets the same numbers.
    """
    was_training = model.training
    model.eval()
    T = model.max_seq_len
    n = (len(data) - 1) // T
    x = data[: n * T].view(n, T)
    y = data[1 : n * T + 1].view(n, T)

    loss_sum, correct = 0.0, 0
    for i in range(0, n, batch_size):
        xb, yb = x[i : i + batch_size].to(device), y[i : i + batch_size].to(device)
        logits, _ = model(xb)
        loss_sum += F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="sum"
        ).item()
        correct += (logits.argmax(-1) == yb).sum().item()
    model.train(was_training)

    loss = loss_sum / (n * T)
    return {
        "loss": loss,
        "perplexity": math.exp(loss),
        "accuracy": 100.0 * correct / (n * T),
        "characters": n * T,
    }


def load_model(path: str, device: str = "cpu") -> MiniLLM:
    """Build the model described by a checkpoint's config and load its weights."""
    info = load_checkpoint(path, device="cpu")
    config = MiniLLaMAConfig.from_dict(info["config"])
    model = MiniLLM(**config.model_dict())
    load_checkpoint(path, model=model, device=device)
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description="Evaluate a MiniLLaMA checkpoint")
    parser.add_argument("--checkpoint", type=str, default=BEST_CHECKPOINT)
    parser.add_argument("--data_path", type=str, default=DATA_PATH)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default="auto", help="cpu, mps, cuda or auto")
    args = parser.parse_args()

    device = pick_device(args.device)
    _, val, test, _ = get_data_splits(args.data_path)
    model = load_model(args.checkpoint, device)

    print(f"{args.checkpoint} on {device}")
    print(f"{'Split':<12}{'Loss':>8}{'Perplexity':>12}{'Accuracy':>10}{'Characters':>12}")
    for name, data in (("validation", val), ("test", test)):
        r = evaluate_split(model, data, args.batch_size, device)
        print(
            f"{name:<12}{r['loss']:>8.4f}{r['perplexity']:>12.2f}"
            f"{r['accuracy']:>9.2f}%{r['characters']:>12,}"
        )


if __name__ == "__main__":
    main()
