"""
Swap one part of the model at a time and see what it does to validation loss.

Every variant is trained from scratch with 3 seeds. Runs with the same seed see
the same batches. Finished runs are kept in results/ablation.json, so the script
can be stopped and started again. The test split is not used here.
"""

import argparse
import json
import os
import statistics
import tempfile
import time

from config import ROOT, MiniLLaMAConfig
from model import MiniLLM
from train import train

VARIANTS = {
    "full model": {},
    "8 key/value heads (MHA)": {"n_kv_heads": 8},
    "LayerNorm": {"norm": "layernorm"},
    "learned positions": {"position": "learned"},
    "GELU feed-forward": {"ffn": "gelu"},
}


def load(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return []


def report(runs):
    base = {r["seed"]: r["validation_loss"] for r in runs if r["variant"] == "full model"}
    print("\n| Variant | Parameters | Validation loss | Accuracy | Change from full model, per seed |")
    print("|---|---:|---:|---:|---|")
    for name in VARIANTS:
        rs = sorted((r for r in runs if r["variant"] == name), key=lambda r: r["seed"])
        if not rs:
            continue
        losses = [r["validation_loss"] for r in rs]
        spread = f" ± {statistics.stdev(losses):.4f}" if len(losses) > 1 else ""
        diffs = ", ".join(f"{r['validation_loss'] - base[r['seed']]:+.4f}" for r in rs if r["seed"] in base)
        accuracy = statistics.mean(r["accuracy"] for r in rs)
        print(f"| {name} | {rs[0]['parameters']:,} | {statistics.mean(losses):.4f}{spread} | {accuracy:.2f}% | {diffs} |")


def main():
    p = argparse.ArgumentParser(description="Ablation study")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--results", type=str, default=os.path.join(ROOT, "results", "ablation.json"))
    p.add_argument("--report", action="store_true", help="Only print the table")
    a = p.parse_args()

    runs = load(a.results)
    if not a.report:
        # One seed of everything first, so a partial result is still a fair comparison
        for seed in a.seeds:
            for name, change in VARIANTS.items():
                if any(r["variant"] == name and r["seed"] == seed and r["steps"] == a.steps for r in runs):
                    continue
                print(f"\n=== {name}, seed {seed}", flush=True)
                config = MiniLLaMAConfig(training_steps=a.steps, seed=seed, eval_interval=500, **change)
                start = time.time()
                with tempfile.TemporaryDirectory() as tmp:
                    _, history = train(config, output_checkpoint=None, plot_path=None,
                                       history_path=os.path.join(tmp, "history.json"))
                runs.append({
                    "variant": name, "seed": seed, "steps": a.steps,
                    "parameters": MiniLLM(**config.model_dict()).get_num_params(),
                    # Loss after the last step, not the best one along the way
                    "validation_loss": history[-1]["validation_loss"],
                    "accuracy": history[-1]["accuracy"],
                    "train_loss": history[-1]["train_loss"],
                    "minutes": round((time.time() - start) / 60, 1),
                })
                with open(a.results, "w") as f:
                    json.dump(runs, f, indent=2)
    report(runs)


if __name__ == "__main__":
    main()
