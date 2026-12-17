"""
Training script for MiniLLaMA.
Supports training from scratch and resuming from checkpoint.
Logs step, train_loss, and validation_loss, and saves training_history.json and loss_curve.png.
"""

import argparse
import json
import math
import os
import time
from typing import Dict, Any, List

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from config import MiniLLaMAConfig
from model import MiniLLM
from tokenizer import CharTokenizer
from checkpoint import save_checkpoint, load_checkpoint
from evaluate import get_data_splits, get_batch, evaluate_model


def plot_loss_curve(
    train_history: List[Dict[str, Any]],
    output_path: str = "loss_curve.png",
    title: str = "MiniLLaMA Training vs Validation Loss",
):
    """
    Plots training and validation loss curves.
    """
    steps = [h["step"] for h in train_history]
    train_losses = [h["train_loss"] for h in train_history]
    val_losses = [h["validation_loss"] for h in train_history]

    plt.figure(figsize=(9, 5), dpi=150)
    plt.plot(steps, train_losses, "b-o", label="Training Loss", markersize=4, alpha=0.85)
    plt.plot(steps, val_losses, "r-s", label="Validation Loss", markersize=4, alpha=0.85)

    plt.title(title, fontsize=14, fontweight="bold")
    plt.xlabel("Training Steps", fontsize=12)
    plt.ylabel("Loss (Cross-Entropy)", fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Loss curve saved to: {output_path}")


def train(
    config: MiniLLaMAConfig,
    resume_path: str = None,
    output_checkpoint: str = "MiniLLaMA_best.pt",
    history_path: str = "training_history.json",
    plot_path: str = "loss_curve.png",
    data_path: str = "shakespeare.txt",
):
    # Set seed
    torch.manual_seed(config.seed)

    # Determine device
    if config.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = config.device
    print(f"Using device: {device}")

    # Load dataset
    train_data, val_data, tokenizer = get_data_splits(data_path)
    print(f"Dataset: {len(train_data):,} train tokens, {len(val_data):,} val tokens, vocab size: {len(tokenizer)}")

    # Model
    model = MiniLLM(**config.model_dict()).to(device)
    print(f"Model parameters: {model.get_num_params():,}")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    start_step = 0
    best_val_loss = float("inf")
    history: List[Dict[str, Any]] = []

    # Resume if requested
    if resume_path and os.path.exists(resume_path):
        print(f"Resuming training from: {resume_path}")
        ckpt_info = load_checkpoint(resume_path, model=model, optimizer=optimizer, device=device)
        start_step = ckpt_info["step"] + 1
        best_val_loss = ckpt_info["best_val_loss"]
        if ckpt_info["rng_state"] is not None:
            torch.set_rng_state(ckpt_info["rng_state"].cpu())
        if os.path.exists(history_path):
            with open(history_path, "r") as f:
                try:
                    data = json.load(f)
                    if isinstance(data, dict):
                        historical_history = data.get("historical_run", [])
                        history = data.get("current_run", [])
                    else:
                        historical_history = []
                        history = data
                except Exception:
                    historical_history = []
                    history = []
        else:
            historical_history = []
        print(f"Resumed at step {start_step} with best_val_loss: {best_val_loss:.4f}")
    else:
        historical_history = []
        if os.path.exists("historical_training_history.json"):
            try:
                with open("historical_training_history.json") as f:
                    historical_history = json.load(f)
            except Exception:
                historical_history = []

    if start_step >= config.training_steps:
        print(f"Training already completed (step {start_step} >= {config.training_steps}).")
        return model, history

    last_checkpoint = os.path.splitext(output_checkpoint)[0] + "_last.pt"

    print(f"Starting training from step {start_step} to {config.training_steps}...")
    start_time = time.time()
    model.train()

    for step in range(start_step, config.training_steps):
        # Fetch batch
        xb, yb = get_batch(train_data, config.batch_size, config.max_seq_len, device=device)

        # Forward pass
        logits, loss = model(xb, yb)

        # Backward & Optimize
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # Logging
        if step % config.log_interval == 0:
            elapsed = time.time() - start_time
            print(f"Step {step:5d}/{config.training_steps} | Loss: {loss.item():.4f} | Elapsed: {elapsed:.1f}s")

        # Evaluation & checkpointing
        if step % config.eval_interval == 0 or step == config.training_steps - 1:
            eval_res = evaluate_model(
                model=model,
                val_data=val_data,
                batch_size=config.batch_size,
                context_len=config.max_seq_len,
                eval_steps=config.eval_steps,
                device=device,
                seed=config.seed + step,
            )

            # Also compute quick training loss estimate
            model.eval()
            with torch.no_grad():
                tr_xb, tr_yb = get_batch(train_data, config.batch_size, config.max_seq_len, device=device)
                _, tr_loss = model(tr_xb, tr_yb)
            model.train()

            current_train_loss = tr_loss.item()
            current_val_loss = eval_res["val_loss"]

            entry = {
                "step": step,
                "train_loss": round(current_train_loss, 4),
                "validation_loss": round(current_val_loss, 4),
                "perplexity": round(eval_res["perplexity"], 2),
                "accuracy": round(eval_res["accuracy"], 2),
            }
            history.append(entry)

            # Save history JSON
            save_payload = (
                {"historical_run": historical_history, "current_run": history}
                if historical_history
                else history
            )
            with open(history_path, "w") as f:
                json.dump(save_payload, f, indent=2)

            print(
                f">>> Eval @ {step:5d}: train={current_train_loss:.4f}, "
                f"val={current_val_loss:.4f}, ppl={eval_res['perplexity']:.2f}, "
                f"acc={eval_res['accuracy']:.2f}%"
            )

            # Save best checkpoint, plus the latest one so --resume can
            # continue from where training actually stopped
            is_best = current_val_loss < best_val_loss
            if is_best:
                best_val_loss = current_val_loss
            ckpt_kwargs = dict(
                model=model,
                optimizer=optimizer,
                step=step,
                best_val_loss=best_val_loss,
                train_losses=[h["train_loss"] for h in history],
                val_losses=[h["validation_loss"] for h in history],
                config=config,
                training_config=config,
            )
            save_checkpoint(path=last_checkpoint, **ckpt_kwargs)
            if is_best:
                save_checkpoint(path=output_checkpoint, **ckpt_kwargs)
                print(f"*** Best model saved to {output_checkpoint} (val_loss: {best_val_loss:.4f}) ***")

    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time:.2f} seconds ({total_time / 60:.1f} minutes).")

    # Generate loss curve plot
    if history:
        plot_loss_curve(history, output_path=plot_path)

    return model, history


def main():
    parser = argparse.ArgumentParser(description="Train MiniLLaMA")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Checkpoint to resume from (use MiniLLaMA_best_last.pt to continue from the latest eval step)",
    )
    parser.add_argument("--checkpoint", type=str, default="MiniLLaMA_best.pt", help="Output checkpoint path")
    parser.add_argument("--steps", type=int, default=3000, help="Total training steps")
    parser.add_argument("--device", type=str, default="auto", help="Compute device")
    parser.add_argument("--data_path", type=str, default="shakespeare.txt", help="Path to shakespeare.txt")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--eval_interval", type=int, default=250)
    parser.add_argument("--log_interval", type=int, default=50)
    args = parser.parse_args()

    cfg = MiniLLaMAConfig(
        training_steps=args.steps,
        device=args.device,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        eval_interval=args.eval_interval,
        log_interval=args.log_interval,
    )

    train(
        config=cfg,
        resume_path=args.resume,
        output_checkpoint=args.checkpoint,
        data_path=args.data_path,
    )


if __name__ == "__main__":
    main()
