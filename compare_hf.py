"""
Load MiniLLaMA's weights into Hugging Face's LlamaForCausalLM and check that
both give the same scores. Needs requirements-dev.txt.
"""

import argparse
import time

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from config import BEST_CHECKPOINT
from evaluate import get_data_splits, load_model
from model import MiniLLM


def rope_order(weight: torch.Tensor, n_heads: int) -> torch.Tensor:
    """
    RoPE rotates pairs of numbers. model.py pairs neighbours (0,1), (2,3), ...
    Hugging Face pairs the first half of a head with the second half. Moving the
    even rows of each head in front of the odd rows turns one into the other.
    """
    head_dim = weight.shape[0] // n_heads
    heads = weight.view(n_heads, head_dim, -1)
    return torch.cat([heads[:, ::2], heads[:, 1::2]], dim=1).reshape_as(weight)


def to_hugging_face(model: MiniLLM, reorder: bool = True) -> LlamaForCausalLM:
    """reorder=False skips the RoPE reordering, to show that the check notices the mistake."""
    order = rope_order if reorder else (lambda weight, n_heads: weight)
    config = LlamaConfig(
        vocab_size=model.vocab_size, hidden_size=model.d_model,
        intermediate_size=model.ffn_hidden_dim, num_hidden_layers=model.n_layers,
        num_attention_heads=model.n_heads, num_key_value_heads=model.n_kv_heads,
        max_position_embeddings=model.max_seq_len, rms_norm_eps=1e-6, rope_theta=10000.0,
        tie_word_embeddings=True, hidden_act="silu", attention_bias=False, mlp_bias=False,
    )
    weights = {
        "model.embed_tokens.weight": model.token_emb.weight,
        "lm_head.weight": model.token_emb.weight,
        "model.norm.weight": model.final_norm.weight,
    }
    for i, layer in enumerate(model.layers):
        p = f"model.layers.{i}."
        weights.update({
            p + "input_layernorm.weight": layer.attn_norm.weight,
            p + "self_attn.q_proj.weight": order(layer.attention.q_proj.weight, model.n_heads),
            p + "self_attn.k_proj.weight": order(layer.attention.k_proj.weight, model.n_kv_heads),
            p + "self_attn.v_proj.weight": layer.attention.v_proj.weight,
            p + "self_attn.o_proj.weight": layer.attention.o_proj.weight,
            p + "post_attention_layernorm.weight": layer.ffn_norm.weight,
            p + "mlp.gate_proj.weight": layer.ffn.w_gate.weight,
            p + "mlp.up_proj.weight": layer.ffn.w_up.weight,
            p + "mlp.down_proj.weight": layer.ffn.w_down.weight,
        })
    hf = LlamaForCausalLM(config)
    hf.load_state_dict({k: v.detach().clone() for k, v in weights.items()}, strict=True)
    return hf.eval()


@torch.no_grad()
def greedy_ours(model, idx, n):
    from generate import generate_with_cache
    return generate_with_cache(model, idx, max_new_tokens=n, temperature=0.0)


@torch.no_grad()
def greedy_hf(hf, idx, n):
    """Same loop as ours, so the timing compares the models and not HF's generate()."""
    out = hf(idx, use_cache=True)
    token = out.logits[:, -1:].argmax(-1)
    idx = torch.cat([idx, token], dim=1)
    for _ in range(n - 1):
        out = hf(token, past_key_values=out.past_key_values, use_cache=True)
        token = out.logits[:, -1:].argmax(-1)
        idx = torch.cat([idx, token], dim=1)
    return idx


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default=BEST_CHECKPOINT)
    a = p.parse_args()

    model = load_model(a.checkpoint)
    hf = to_hugging_face(model)
    _, _, test, tok = get_data_splits()

    x = test[: 64 * 256].view(64, 256)
    with torch.no_grad():
        ours, theirs = model(x)[0], hf(x).logits
    print(f"Characters scored:            {x.numel():,}")
    print(f"Largest score difference:     {(ours - theirs).abs().max().item():.2e}")
    print(f"Same top choice:              {(ours.argmax(-1) == theirs.argmax(-1)).float().mean().item() * 100:.2f}%")
    with torch.no_grad():
        unordered = to_hugging_face(model, reorder=False)(x).logits
    print(f"Without the RoPE reordering:  {(ours - unordered).abs().max().item():.1f} largest difference")

    prompt = torch.tensor([tok.encode("ROMEO:\n")])
    times = {"ours": [], "hf": []}
    for _ in range(6):
        t = time.perf_counter(); g1 = greedy_ours(model, prompt, 200); times["ours"].append(time.perf_counter() - t)
        t = time.perf_counter(); g2 = greedy_hf(hf, prompt, 200); times["hf"].append(time.perf_counter() - t)
    print(f"Same 200 greedy characters:   {torch.equal(g1, g2)}")
    for name, label in (("ours", "MiniLLaMA"), ("hf", "Hugging Face")):
        median = sorted(times[name][1:])[2]  # first run is warmup
        print(f"{label + ', cached, CPU:':<30}{200 / median:.0f} characters/s (median of 5)")


if __name__ == "__main__":
    main()
