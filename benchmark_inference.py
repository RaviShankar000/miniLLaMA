"""
Reproducible inference benchmark for MiniLLaMA.
Compares autoregressive generation with and without KV cache,
and benchmarks forward-pass latency across various context lengths.
"""

import argparse
import platform
import time
from typing import Dict, Any, List
import torch

from config import MiniLLaMAConfig
from model import MiniLLM
from tokenizer import CharTokenizer
from checkpoint import load_checkpoint
from generate import generate_no_cache, generate_with_cache


def sync_device(device: str):
    """Synchronize device before/after timing."""
    if "cuda" in device:
        torch.cuda.synchronize()
    elif "mps" in device and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def get_memory_info(device: str) -> str:
    """Report memory usage if available on current hardware."""
    if "cuda" in device and torch.cuda.is_available():
        allocated = torch.cuda.max_memory_allocated() / (1024 ** 2)
        reserved = torch.cuda.max_memory_reserved() / (1024 ** 2)
        return f"{allocated:.2f} MB allocated, {reserved:.2f} MB reserved"
    elif "mps" in device and hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
        try:
            allocated = torch.mps.current_allocated_memory() / (1024 ** 2)
            return f"{allocated:.2f} MB MPS allocated"
        except Exception:
            return "MPS memory tracking not supported"
    else:
        try:
            import resource
            usage_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # On macOS, ru_maxrss is in bytes; on Linux it is in KB
            if platform.system() == "Darwin":
                usage_mb = usage_kb / (1024 ** 2)
            else:
                usage_mb = usage_kb / 1024
            return f"Process Max RSS: {usage_mb:.2f} MB"
        except Exception:
            return "N/A (CPU tracking unavailable)"


@torch.no_grad()
def benchmark_generation(
    model: torch.nn.Module,
    prompt_tokens: torch.Tensor,
    gen_len: int = 200,
    warmup: int = 3,
    repetitions: int = 5,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Benchmark generation with and without KV cache using identical settings.
    """
    model.eval()

    # Warmup runs
    for _ in range(warmup):
        _ = generate_no_cache(model, prompt_tokens.clone(), max_new_tokens=20, temperature=0.0)
        _ = generate_with_cache(model, prompt_tokens.clone(), max_new_tokens=20, temperature=0.0)
    sync_device(device)

    # 1. Benchmark without KV Cache
    no_cache_times: List[float] = []
    for _ in range(repetitions):
        sync_device(device)
        t0 = time.perf_counter()
        _ = generate_no_cache(model, prompt_tokens.clone(), max_new_tokens=gen_len, temperature=0.0)
        sync_device(device)
        t1 = time.perf_counter()
        no_cache_times.append(t1 - t0)

    # 2. Benchmark with KV Cache
    cache_times: List[float] = []
    for _ in range(repetitions):
        sync_device(device)
        t0 = time.perf_counter()
        _ = generate_with_cache(model, prompt_tokens.clone(), max_new_tokens=gen_len, temperature=0.0)
        sync_device(device)
        t1 = time.perf_counter()
        cache_times.append(t1 - t0)

    avg_no_cache_sec = sum(no_cache_times) / len(no_cache_times)
    avg_cache_sec = sum(cache_times) / len(cache_times)

    no_cache_tps = gen_len / avg_no_cache_sec
    cache_tps = gen_len / avg_cache_sec

    no_cache_ms_per_tok = (avg_no_cache_sec / gen_len) * 1000.0
    cache_ms_per_tok = (avg_cache_sec / gen_len) * 1000.0

    speedup = avg_no_cache_sec / avg_cache_sec

    return {
        "no_cache_sec": avg_no_cache_sec,
        "cache_sec": avg_cache_sec,
        "no_cache_tps": no_cache_tps,
        "cache_tps": cache_tps,
        "no_cache_ms": no_cache_ms_per_tok,
        "cache_ms": cache_ms_per_tok,
        "speedup": speedup,
        "memory": get_memory_info(device),
    }


@torch.no_grad()
def benchmark_forward_pass(
    model: torch.nn.Module,
    context_lengths: List[int] = [32, 64, 128, 256],
    batch_size: int = 1,
    warmup: int = 10,
    repetitions: int = 50,
    device: str = "cpu",
) -> Dict[int, float]:
    """
    Benchmark forward pass latency across context lengths.
    """
    model.eval()
    results = {}

    for ctx in context_lengths:
        dummy_input = torch.randint(0, model.vocab_size, (batch_size, ctx), device=device)

        # Warmup
        for _ in range(warmup):
            _ = model(dummy_input)
        sync_device(device)

        times = []
        for _ in range(repetitions):
            sync_device(device)
            t0 = time.perf_counter()
            _ = model(dummy_input)
            sync_device(device)
            t1 = time.perf_counter()
            times.append(t1 - t0)

        avg_ms = (sum(times) / len(times)) * 1000.0
        results[ctx] = avg_ms

    return results


def main():
    parser = argparse.ArgumentParser(description="Inference Benchmark for MiniLLaMA")
    parser.add_argument("--checkpoint", type=str, default="MiniLLaMA_best.pt")
    parser.add_argument("--prompt", type=str, default="ROMEO:")
    parser.add_argument("--gen_len", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--device", type=str, default="auto")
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

    print("=" * 60)
    print("MINILLAMA INFERENCE BENCHMARK")
    print("=" * 60)
    print(f"Device:           {device}")
    print(f"OS:               {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"PyTorch Version:  {torch.__version__}")

    cfg = MiniLLaMAConfig()
    model = MiniLLM(**cfg.model_dict()).to(device)
    print(f"Parameters:       {model.get_num_params():,}")

    try:
        load_checkpoint(args.checkpoint, model=model, device=device)
        print(f"Loaded checkpoint: {args.checkpoint}")
    except Exception as e:
        print(f"Notice: Running with initialized weights ({e})")

    tokenizer = CharTokenizer()
    prompt_ids = tokenizer.encode(args.prompt)
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    print(f"Prompt:           {args.prompt!r} (length: {len(prompt_ids)})")
    print(f"Generated Length: {args.gen_len} tokens")
    print(f"Warmup Runs:      {args.warmup}")
    print(f"Repetitions:      {args.repetitions}")
    print("\nRunning generation benchmark (Greedy decoding)...")

    gen_res = benchmark_generation(
        model=model,
        prompt_tokens=prompt_tensor,
        gen_len=args.gen_len,
        warmup=args.warmup,
        repetitions=args.repetitions,
        device=device,
    )

    print("\n" + "=" * 60)
    print("GENERATION RESULTS (No-Cache vs KV-Cache)")
    print("=" * 60)
    print(f"{'Metric':<25} | {'Without KV Cache':<16} | {'With KV Cache':<16}")
    print("-" * 65)
    print(f"{'Latency':<25} | {gen_res['no_cache_sec']:<13.4f} s | {gen_res['cache_sec']:<13.4f} s")
    print(f"{'Throughput':<25} | {gen_res['no_cache_tps']:<11.2f} tok/s | {gen_res['cache_tps']:<11.2f} tok/s")
    print(f"{'Per-token Latency':<25} | {gen_res['no_cache_ms']:<11.2f} ms/tok | {gen_res['cache_ms']:<11.2f} ms/tok")
    print("-" * 65)
    print(f"Measured Speedup:         {gen_res['speedup']:.2f}x")
    print(f"Memory:                   {gen_res['memory']}")
    print("=" * 60)

    print("\nRunning forward-pass latency benchmark across context lengths...")
    fwd_res = benchmark_forward_pass(model=model, device=device)

    historical_baseline = {32: 6.07, 64: 5.60, 128: 5.46, 256: 5.76}

    print("\n" + "=" * 60)
    print("FORWARD-PASS LATENCY BENCHMARK")
    print("=" * 60)
    print(f"{'Context Length':<16} | {'Historical Baseline':<20} | {'Current Measured':<18}")
    print("-" * 60)
    for ctx in [32, 64, 128, 256]:
        hist_val = f"{historical_baseline[ctx]:.2f} ms"
        meas_val = f"{fwd_res[ctx]:.2f} ms"
        print(f"{ctx:<16} | {hist_val:<20} | {meas_val:<18}")
    print("=" * 60)


if __name__ == "__main__":
    main()
