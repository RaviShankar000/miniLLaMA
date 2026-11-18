"""
Unit tests for MiniLLaMA decoding strategies and generation.
"""

import pytest
import torch

from config import MiniLLaMAConfig
from model import MiniLLM
from tokenizer import CharTokenizer
from generate import sample_next_token, generate_no_cache, generate_with_cache, generate_text


def test_greedy_decoding():
    logits = torch.tensor([[1.0, 5.0, 2.0, -1.0]])
    tok = sample_next_token(logits, temperature=0.0)
    assert tok.item() == 1


def test_temperature_sampling_distribution():
    torch.manual_seed(42)
    logits = torch.tensor([[1.0, 3.0, 1.0]])
    # Low temperature (0.2) should strongly pick token 1 (prob > 99%)
    samples_low = [sample_next_token(logits, temperature=0.2).item() for _ in range(50)]
    assert samples_low.count(1) >= 45


def test_top_k_sampling_bounds():
    torch.manual_seed(42)
    # Logits where token 0, 1, 2 have high values, others very low
    logits = torch.tensor([[10.0, 9.5, 9.0, 1.0, 0.5, -2.0]])
    for _ in range(30):
        tok = sample_next_token(logits, temperature=1.0, top_k=3).item()
        assert tok in [0, 1, 2], f"Top-k=3 sampled invalid token: {tok}"


def test_generation_token_ids_valid():
    cfg = MiniLLaMAConfig()
    model = MiniLLM(**cfg.model_dict()).eval()

    prompt = torch.randint(0, cfg.vocab_size, (1, 5))
    out = generate_with_cache(model, prompt, max_new_tokens=30, temperature=0.8, top_k=10)

    assert out.shape == (1, 35)
    assert (out >= 0).all()
    assert (out < cfg.vocab_size).all()


def test_cached_vs_uncached_greedy_generation_identical():
    """Verify that greedy generation with and without cache produces the EXACT same tokens."""
    cfg = MiniLLaMAConfig()
    model = MiniLLM(**cfg.model_dict()).eval()

    torch.manual_seed(999)
    prompt = torch.randint(0, cfg.vocab_size, (1, 8))

    with torch.no_grad():
        out_no_cache = generate_no_cache(model, prompt.clone(), max_new_tokens=40, temperature=0.0)
        out_cache = generate_with_cache(model, prompt.clone(), max_new_tokens=40, temperature=0.0)

    assert torch.equal(out_no_cache, out_cache), "Cached and uncached greedy outputs diverged!"


def test_generate_text_helper():
    cfg = MiniLLaMAConfig()
    model = MiniLLM(**cfg.model_dict()).eval()
    tokenizer = CharTokenizer()

    text = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt="ROMEO:",
        max_new_tokens=20,
        temperature=0.0,
        use_cache=True,
    )
    assert text.startswith("ROMEO:")
    assert len(text) == len("ROMEO:") + 20
