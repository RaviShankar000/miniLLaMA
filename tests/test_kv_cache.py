"""
Unit and correctness tests for MiniLLaMA KV Cache.
"""

import pytest
import torch

from config import MiniLLaMAConfig
from model import MiniLLM


def test_kv_cache_structure():
    """Verify that KV cache returns exactly one (k, v) pair per transformer layer
    and caches exactly the original 2 KV heads, NOT the 8 repeated heads."""
    cfg = MiniLLaMAConfig()
    model = MiniLLM(**cfg.model_dict()).eval()

    batch_size = 2
    prompt_len = 10
    x = torch.randint(0, cfg.vocab_size, (batch_size, prompt_len))

    with torch.no_grad():
        logits, _, past_key_values = model(x, use_cache=True)

    # 1. Exactly one pair per layer
    assert len(past_key_values) == cfg.n_layers

    # 2. Compact 2 KV heads (not repeated 8 heads)
    for layer_idx, (k, v) in enumerate(past_key_values):
        assert k.shape == (batch_size, cfg.n_kv_heads, prompt_len, cfg.d_model // cfg.n_heads)
        assert v.shape == (batch_size, cfg.n_kv_heads, prompt_len, cfg.d_model // cfg.n_heads)
        assert k.shape[1] == 2, f"Expected 2 KV heads, got {k.shape[1]}"
        assert v.shape[1] == 2, f"Expected 2 KV heads, got {v.shape[1]}"


@pytest.mark.parametrize("seq_len", [8, 16, 32, 64, 128])
def test_kv_cache_numerical_correctness(seq_len):
    """
    Automated KV-cache correctness test:
    1. Full forward pass on sequence.
    2. Prefill all tokens except the final token.
    3. Generate final token using the KV cache.
    4. Compare cached logits against the corresponding full-forward logits.
    """
    cfg = MiniLLaMAConfig()
    model = MiniLLM(**cfg.model_dict()).eval()

    torch.manual_seed(42 + seq_len)
    x = torch.randint(0, cfg.vocab_size, (1, seq_len))

    with torch.no_grad():
        # 1. Full forward pass
        full_logits, _ = model(x)
        expected_final_logits = full_logits[:, -1, :]

        # 2. Prefill up to seq_len - 1
        prefill_x = x[:, :-1]
        _, _, past_key_values = model(prefill_x, use_cache=True)

        # 3. Decode final token with cache
        final_token = x[:, -1:]
        cached_logits, _, new_key_values = model(
            final_token, past_key_values=past_key_values, use_cache=True
        )
        actual_final_logits = cached_logits[:, 0, :]

        # 4. Compare
        max_diff = (expected_final_logits - actual_final_logits).abs().max().item()

    assert max_diff < 1e-4, f"Seq len {seq_len} max diff {max_diff} exceeded threshold"


def test_kv_cache_autoregressive_step_by_step():
    """Verify that decoding step-by-step token-by-token with KV cache produces
    identical logits to full-forward at each step."""
    cfg = MiniLLaMAConfig()
    model = MiniLLM(**cfg.model_dict()).eval()

    torch.manual_seed(123)
    seq = torch.randint(0, cfg.vocab_size, (1, 12))

    with torch.no_grad():
        # Step 0: prefill first 4 tokens
        prefix = seq[:, :4]
        full_logits, _ = model(prefix)
        _, _, past_kv = model(prefix, use_cache=True)

        # Step 1 through 7: decode one token at a time
        for t in range(4, 12):
            next_tok = seq[:, t : t + 1]
            cached_logits, _, past_kv = model(next_tok, past_key_values=past_kv, use_cache=True)

            # Full forward on sequence up to t
            full_subseq = seq[:, : t + 1]
            ref_logits, _ = model(full_subseq)

            diff = (ref_logits[:, -1, :] - cached_logits[:, 0, :]).abs().max().item()
            assert diff < 1e-4, f"Step {t} logit difference {diff} too high"


def test_kv_cache_boundary_error_on_exceeding_max_len():
    """Verify that attempting to push past max_seq_len raises ValueError."""
    cfg = MiniLLaMAConfig(max_seq_len=16)
    model = MiniLLM(**cfg.model_dict()).eval()

    x = torch.randint(0, cfg.vocab_size, (1, 16))
    with torch.no_grad():
        _, _, past_kv = model(x, use_cache=True)
        # Now pass 1 extra token
        with pytest.raises(ValueError):
            _ = model(torch.tensor([[1]]), past_key_values=past_kv, use_cache=True)
