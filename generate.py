"""
Decoding strategies and autoregressive generation for MiniLLaMA.
Supports greedy decoding, temperature sampling, and top-k sampling,
with both standard (no-cache) and KV-cached inference paths.
"""

from typing import Optional, List, Tuple
import torch
import torch.nn.functional as F

from tokenizer import CharTokenizer


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Sample the next token from unnormalized logits.

    Args:
        logits: Tensor of shape [batch_size, vocab_size] or [vocab_size].
        temperature: Sampling temperature. If <= 0, uses greedy argmax.
        top_k: If specified and > 0, restricts sampling to the top-k logits.
        generator: Random generator to sample with. None uses PyTorch's global one.

    Returns:
        Tensor of shape [batch_size, 1] containing the chosen token IDs.
    """
    if logits.ndim == 1:
        logits = logits.unsqueeze(0)

    # 1. Greedy decoding
    if temperature is None or temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    # 2. Temperature scaling
    scaled_logits = logits / max(temperature, 1e-5)

    # 3. Top-K filtering
    if top_k is not None and top_k > 0:
        k = min(top_k, scaled_logits.size(-1))
        top_values, _ = torch.topk(scaled_logits, k, dim=-1)
        min_allowed = top_values[..., -1, None]
        scaled_logits = torch.where(
            scaled_logits < min_allowed,
            torch.full_like(scaled_logits, float("-inf")),
            scaled_logits,
        )

    # 4. Probabilities & Multinomial sampling
    probs = F.softmax(scaled_logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1, generator=generator)
    return next_token


@torch.no_grad()
def generate_no_cache(
    model: torch.nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int = 200,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    max_seq_len: int = 256,
) -> torch.Tensor:
    """
    Autoregressive generation WITHOUT KV cache.
    Recomputes the full context on each new token.
    """
    model.eval()
    for _ in range(max_new_tokens):
        # Crop context to max_seq_len if necessary
        idx_cond = idx if idx.size(1) <= max_seq_len else idx[:, -max_seq_len:]
        logits, _ = model(idx_cond)
        next_token_logits = logits[:, -1, :]
        next_tok = sample_next_token(
            next_token_logits, temperature=temperature, top_k=top_k
        )
        idx = torch.cat([idx, next_tok], dim=1)
    return idx


@torch.no_grad()
def generate_with_cache(
    model: torch.nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int = 200,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    max_seq_len: int = 256,
) -> torch.Tensor:
    """
    Autoregressive generation WITH real KV cache.
    Prefills prompt once, then evaluates only single new tokens.
    Safely rebuilds the cache if context exceeds max_seq_len.
    """
    model.eval()
    if max_new_tokens <= 0:
        return idx

    # 1. Prefill step: process prompt tokens once (only the last window fits,
    #    but the full prompt is kept in the returned sequence)
    logits, _, past_key_values = model(idx[:, -max_seq_len:], use_cache=True)
    next_tok = sample_next_token(
        logits[:, -1, :], temperature=temperature, top_k=top_k
    )
    idx = torch.cat([idx, next_tok], dim=1)

    # 2. Cached generation loop
    for _ in range(max_new_tokens - 1):
        cached_len = past_key_values[0][0].shape[2]

        # Context boundary check: if full, rebuild the cache from the latest
        # window. next_tok is already the last entry of idx and gets fed below,
        # so it must be left out of the rebuilt cache.
        if cached_len + 1 > max_seq_len:
            recent_context = idx[:, -max_seq_len:-1]
            _, _, past_key_values = model(recent_context, use_cache=True)

        # Single-token forward pass with cached K/V
        logits, _, past_key_values = model(
            next_tok, past_key_values=past_key_values, use_cache=True
        )
        next_tok = sample_next_token(
            logits[:, -1, :], temperature=temperature, top_k=top_k
        )
        idx = torch.cat([idx, next_tok], dim=1)

    return idx


@torch.no_grad()
def generate_text(
    model: torch.nn.Module,
    tokenizer: CharTokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    use_cache: bool = True,
    device: str = "cpu",
    seed: Optional[int] = None,
) -> str:
    """
    High-level string-to-string generation helper.
    """
    if seed is not None:
        torch.manual_seed(seed)

    input_ids = tokenizer.encode(prompt)
    if len(input_ids) == 0:
        input_ids = [0]
    idx = torch.tensor([input_ids], dtype=torch.long, device=device)

    max_seq_len = getattr(model, "max_seq_len", 256)
    if use_cache:
        output_ids = generate_with_cache(
            model=model,
            idx=idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            max_seq_len=max_seq_len,
        )
    else:
        output_ids = generate_no_cache(
            model=model,
            idx=idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            max_seq_len=max_seq_len,
        )

    return tokenizer.decode(output_ids[0].tolist())
