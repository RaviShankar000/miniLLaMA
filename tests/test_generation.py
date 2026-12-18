"""
Unit tests for MiniLLaMA decoding strategies and generation.
"""

import pytest
import torch

import generate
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


def test_cache_matches_no_cache_past_context_window(monkeypatch):
    # An untrained model tends to repeat one token under greedy decoding, which
    # hides a duplicated token in the context. So feed the same varied tokens to
    # both paths and compare the logits at every step instead of the output text.
    torch.manual_seed(0)
    model = MiniLLM(vocab_size=65, d_model=64, n_layers=2, n_heads=4,
                    n_kv_heads=2, ffn_hidden_dim=128, max_seq_len=16).eval()
    prompt = torch.randint(0, 65, (1, 5))
    script = torch.randint(0, 65, (40,))

    def run(generate_fn):
        seen = []

        def scripted_sampler(logits, temperature=1.0, top_k=None):
            seen.append(logits)
            return script[len(seen) - 1].view(1, 1)

        monkeypatch.setattr(generate, "sample_next_token", scripted_sampler)
        generate_fn(model, prompt.clone(), max_new_tokens=40, max_seq_len=16)
        return torch.cat(seen)

    cached = run(generate.generate_with_cache)
    uncached = run(generate.generate_no_cache)
    assert cached.shape == uncached.shape == (40, 65)
    assert torch.allclose(cached, uncached, atol=1e-5)


def test_zero_new_tokens_returns_prompt():
    model = MiniLLM(**MiniLLaMAConfig().model_dict()).eval()
    prompt = torch.randint(0, 65, (1, 8))
    assert torch.equal(generate_with_cache(model, prompt.clone(), max_new_tokens=0), prompt)
    assert torch.equal(generate_no_cache(model, prompt.clone(), max_new_tokens=0), prompt)


def test_long_prompt_is_kept_in_output():
    torch.manual_seed(0)
    model = MiniLLM(vocab_size=65, d_model=64, n_layers=2, n_heads=4,
                    n_kv_heads=2, ffn_hidden_dim=128, max_seq_len=16).eval()
    prompt = torch.randint(0, 65, (1, 30))
    out = generate_with_cache(model, prompt.clone(), max_new_tokens=5,
                              temperature=0.0, max_seq_len=16)
    assert out.shape[1] == 35
    assert torch.equal(out[:, :30], prompt)


def test_forward_rejects_input_longer_than_context():
    model = MiniLLM(vocab_size=65, d_model=64, n_layers=2, n_heads=4,
                    n_kv_heads=2, ffn_hidden_dim=128, max_seq_len=16).eval()
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        model(torch.zeros(1, 17, dtype=torch.long))


def small_model():
    torch.manual_seed(0)
    return MiniLLM(vocab_size=65, d_model=64, n_layers=2, n_heads=4,
                   n_kv_heads=2, ffn_hidden_dim=128, max_seq_len=16).eval()


def test_same_seed_gives_same_text():
    model, tokenizer = small_model(), CharTokenizer()
    write = lambda seed: generate_text(model, tokenizer, "ROMEO:", max_new_tokens=30,
                                       temperature=1.0, seed=seed)
    assert write(7) == write(7)
    assert write(7) != write(8)


def test_empty_prompt_starts_from_a_new_line():
    text = generate_text(small_model(), CharTokenizer(), "", max_new_tokens=5, temperature=0.0)
    assert text.startswith("\n") and len(text) == 6


def test_unknown_characters_are_left_out_of_the_prompt():
    tokenizer = CharTokenizer()
    assert tokenizer.decode(tokenizer.encode("Hi 2026, café!")) == "Hi , caf!"


def test_own_random_generator_ignores_the_global_one():
    # The page gives each run its own generator, so other users of PyTorch's
    # global generator (another visitor, for example) can't change its text
    logits = torch.linspace(-2, 2, 65).unsqueeze(0)

    def draws(generator, disturb):
        out = []
        for _ in range(20):
            if disturb:
                torch.rand(3)
            out.append(sample_next_token(logits, temperature=1.0, generator=generator).item())
        return out

    alone = draws(torch.Generator().manual_seed(7), disturb=False)
    disturbed = draws(torch.Generator().manual_seed(7), disturb=True)
    torch.manual_seed(7)
    global_seed = [sample_next_token(logits, temperature=1.0).item() for _ in range(20)]
    assert alone == disturbed == global_seed
