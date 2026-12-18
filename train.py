"""
Train MiniLLaMA, from scratch or from a checkpoint.

Learning rate: linear warmup, then cosine decay. The best checkpoint is chosen
by loss on the whole validation split; the test split is never touched here.
"""

import argparse
import json
import math
import os
import time
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from checkpoint import load_checkpoint, save_checkpoint
from config import BEST_CHECKPOINT, DATA_PATH, LOSS_CURVE, MiniLLaMAConfig
from evaluate import evaluate_split, get_batch, get_data_splits, pick_device
from model import MiniLLM


def learning_rate_at(step: int, config: MiniLLaMAConfig) -> float:
    """Linear warmup to the peak, then cosine down to the minimum."""
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    span = max(1, config.training_steps - 1 - config.warmup_steps)
    progress = min(1.0, (step - config.warmup_steps) / span)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return config.min_learning_rate + cosine * (config.learning_rate - config.min_learning_rate)


def plot_loss_curve(history: List[Dict[str, Any]], path: str):
    steps = [h["step"] for h in history]
    plt.figure(figsize=(9, 5), dpi=150)
    plt.plot(steps, [h["train_loss"] for h in history], "b-o", label="Training loss", markersize=4)
    plt.plot(steps, [h["validation_loss"] for h in history], "r-s", label="Validation loss", markersize=4)
    plt.xlabel("Training step")
    plt.ylabel("Cross-entropy loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def train(
    config: MiniLLaMAConfig,
    resume_path: Optional[str] = None,
    output_checkpoint: Optional[str] = BEST_CHECKPOINT,
    history_path: str = "training_history.json",
    plot_path: Optional[str] = LOSS_CURVE,
    data_path: str = DATA_PATH,
):
    """output_checkpoint=None trains without saving any weights (ablation runs)."""
    device = pick_device(config.device)
    train_data, val_data, _, _ = get_data_splits(data_path)

    torch.manual_seed(config.seed)
    model = MiniLLM(**config.model_dict()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    # Reseed so that runs with the same seed see the same batches even if their
    # models used a different amount of randomness to initialise
    torch.manual_seed(config.seed)

    start_step, best_val_loss = 0, float("inf")
    history: List[Dict[str, Any]] = []
    if resume_path:
        info = load_checkpoint(resume_path, model=model, optimizer=optimizer, device=device)
        start_step = info["step"] + 1
        best_val_loss = info["best_val_loss"]
        if info["rng_state"] is not None:
            torch.set_rng_state(info["rng_state"].cpu())
        if os.path.exists(history_path):
            with open(history_path) as f:
                history = [h for h in json.load(f) if h["step"] <= start_step]
        print(f"Resumed from {resume_path} at step {start_step}")

    print(f"{model.get_num_params():,} parameters, {device}, steps {start_step} to {config.training_steps}")
    start_time = time.time()
    model.train()

    for step in range(start_step, config.training_steps):
        lr = learning_rate_at(step, config)
        for group in optimizer.param_groups:
            group["lr"] = lr

        xb, yb = get_batch(train_data, config.batch_size, config.max_seq_len, device=device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step % config.log_interval == 0:
            print(f"step {step:5d} | loss {loss.item():.4f} | lr {lr:.2e} | {time.time() - start_time:.0f}s", flush=True)

        done = step + 1
        if done % config.eval_interval == 0 or done == config.training_steps:
            val = evaluate_split(model, val_data, config.batch_size, device)
            # Same amount of training text, scored the same way (dropout off)
            trn = evaluate_split(model, train_data[: len(val_data)], config.batch_size, device)
            history.append({
                "step": done,
                "train_loss": round(trn["loss"], 4),
                "validation_loss": round(val["loss"], 4),
                "perplexity": round(val["perplexity"], 2),
                "accuracy": round(val["accuracy"], 2),
            })
            with open(history_path, "w") as f:
                json.dump(history, f, indent=2)
            print(f">>> {done} steps: train {trn['loss']:.4f}, val {val['loss']:.4f}, acc {val['accuracy']:.2f}%", flush=True)

            is_best = val["loss"] < best_val_loss
            best_val_loss = min(best_val_loss, val["loss"])
            if output_checkpoint:
                saved = dict(
                    model=model, step=step, best_val_loss=best_val_loss,
                    train_losses=[h["train_loss"] for h in history],
                    val_losses=[h["validation_loss"] for h in history],
                    config=config,
                )
                # The latest one keeps the optimizer state so it can be resumed;
                # the best one is only for using the model, so it stays small
                last = os.path.splitext(output_checkpoint)[0] + "_last.pt"
                save_checkpoint(path=last, optimizer=optimizer, **saved)
                if is_best:
                    save_checkpoint(path=output_checkpoint, **saved)

    print(f"Finished in {(time.time() - start_time) / 60:.1f} minutes")
    if history and plot_path:
        plot_loss_curve(history, plot_path)
    return model, history


def main():
    d = MiniLLaMAConfig()
    p = argparse.ArgumentParser(description="Train MiniLLaMA")
    p.add_argument("--resume", type=str, default=None, help="A *_last.pt checkpoint to continue from")
    p.add_argument("--checkpoint", type=str, default=BEST_CHECKPOINT, help="Where to save the best model")
    p.add_argument("--history", type=str, default="training_history.json")
    p.add_argument("--plot", type=str, default=LOSS_CURVE)
    p.add_argument("--data_path", type=str, default=DATA_PATH)
    p.add_argument("--steps", type=int, default=d.training_steps)
    p.add_argument("--batch_size", type=int, default=d.batch_size)
    p.add_argument("--learning_rate", type=float, default=d.learning_rate, help="Peak learning rate")
    p.add_argument("--warmup_steps", type=int, default=d.warmup_steps)
    p.add_argument("--dropout", type=float, default=d.dropout)
    p.add_argument("--eval_interval", type=int, default=d.eval_interval)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--device", type=str, default="auto")
    a = p.parse_args()

    train(
        MiniLLaMAConfig(
            training_steps=a.steps, batch_size=a.batch_size, learning_rate=a.learning_rate,
            warmup_steps=a.warmup_steps, dropout=a.dropout, eval_interval=a.eval_interval,
            seed=a.seed, device=a.device,
        ),
        resume_path=a.resume, output_checkpoint=a.checkpoint,
        history_path=a.history, plot_path=a.plot, data_path=a.data_path,
    )


if __name__ == "__main__":
    main()
