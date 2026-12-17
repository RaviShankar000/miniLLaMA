"""
Authoritative MiniLLaMA Model Implementation.

Decoder-only Transformer with:
- RMSNorm
- Rotary Position Embeddings (RoPE)
- Grouped Query Attention (GQA) with KV Cache
- SwiGLU Feed-Forward Network
- Tied token embedding and LM head
"""

import math
from typing import Optional, Tuple, List, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.
    x_norm = x / sqrt(mean(x^2) + eps) * weight
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * norm * self.weight


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, base: float = 10000.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Precompute cosine and sine tables for RoPE.
    """
    freqs = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_seq_len).float()
    angles = torch.outer(positions, freqs)  # [max_seq_len, head_dim // 2]
    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """
    Apply rotary embeddings to a tensor.
    x: [batch, n_heads, seq_len, head_dim]
    cos, sin: [seq_len, head_dim // 2]
    """
    seq_len = x.shape[2]
    cos = cos[:seq_len].unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, head_dim // 2]
    sin = sin[:seq_len].unsqueeze(0).unsqueeze(0)

    x1 = x[..., ::2]   # even dimensions
    x2 = x[..., 1::2]  # odd dimensions

    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos

    return torch.stack([out1, out2], dim=-1).flatten(-2)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    Repeat KV heads to match the number of query heads.
    x: [batch, n_kv_heads, seq_len, head_dim]
    Returns: [batch, n_kv_heads * n_rep, seq_len, head_dim]
    """
    if n_rep == 1:
        return x
    b, n_kv, seq, hd = x.shape
    return (
        x[:, :, None, :, :]
        .expand(b, n_kv, n_rep, seq, hd)
        .reshape(b, n_kv * n_rep, seq, hd)
    )


class SwiGLU(nn.Module):
    """
    SwiGLU Feed-Forward Network:
    out = (silu(x @ W_gate) * (x @ W_up)) @ W_down
    """

    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.dropout = dropout
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.w_gate(x))
        up = self.w_up(x)
        out = self.w_down(gate * up)
        if self.dropout > 0.0:
            out = F.dropout(out, p=self.dropout, training=self.training)
        return out


class GELUMLP(nn.Module):
    """
    Plain two-matrix feed-forward network, only used as an ablation of SwiGLU.
    """

    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.dropout = dropout
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.w_down(F.gelu(self.w_up(x)))
        return F.dropout(out, p=self.dropout, training=self.training)


def make_norm(kind: str, dim: int) -> nn.Module:
    return {"rmsnorm": RMSNorm, "layernorm": nn.LayerNorm}[kind](dim)


def make_ffn(kind: str, d_model: int, hidden_dim: int, dropout: float) -> nn.Module:
    if kind == "gelu":
        # 2 matrices instead of 3, so 1.5x the width keeps the parameter count equal
        return GELUMLP(d_model, hidden_dim * 3 // 2, dropout=dropout)
    return {"swiglu": SwiGLU}[kind](d_model, hidden_dim, dropout=dropout)


class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention (GQA) with RoPE and KV Cache.
    n_heads query heads, n_kv_heads key/value heads.
    Groups of (n_heads // n_kv_heads) query heads share one KV pair.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        dropout: float = 0.0,
        use_rope: bool = True,
    ):
        super().__init__()
        self.use_rope = use_rope
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        assert n_heads % n_kv_heads == 0, f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})"

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass for GQA.

        past_kv: Optional tuple (past_k, past_v) where each tensor has shape
                 [batch, n_kv_heads, past_len, head_dim].
        use_cache: If True, returns (out, (new_k, new_v)) where new_k, new_v
                   contain the compact n_kv_heads representation.
        """
        b, seq, _ = x.shape

        # 1. Project Q, K, V for the input tokens in x
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 2. Reshape into heads: [batch, n_heads, seq_len, head_dim]
        q = q.view(b, seq, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # 3. Position offset for RoPE when using cache
        if past_kv is not None:
            position_offset = past_kv[0].shape[2]
        else:
            position_offset = 0

        # Slice RoPE frequencies with position offset
        cos = rope_cos[position_offset : position_offset + seq]
        sin = rope_sin[position_offset : position_offset + seq]

        # Apply RoPE to Q and K (not V!)
        if self.use_rope:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        # 4. KV Cache update: concatenate along sequence dimension (dim=2)
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        # Save compact cache (2 KV heads, NOT 8 repeated heads!)
        new_kv = (k, v)

        # 5. Repeat KV heads to match Q heads for attention
        k_rep = repeat_kv(k, self.n_rep)
        v_rep = repeat_kv(v, self.n_rep)

        # 6. Scaled dot-product attention
        total_seq = k_rep.shape[2]
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = (q @ k_rep.transpose(-2, -1)) * scale  # [b, n_heads, seq, total_seq]

        # Causal masking:
        # A query at index `i` (absolute position `position_offset + i`) can only
        # attend to keys up to index `position_offset + i`.
        if past_kv is None and seq > 1:
            mask = torch.triu(
                torch.ones(seq, seq, device=x.device, dtype=torch.bool), diagonal=1
            )
            scores = scores.masked_fill(mask, float("-inf"))
        elif past_kv is not None and seq > 1:
            mask = torch.triu(
                torch.ones(seq, total_seq, device=x.device, dtype=torch.bool),
                diagonal=position_offset + 1,
            )
            scores = scores.masked_fill(mask, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        if self.dropout > 0.0:
            weights = F.dropout(weights, p=self.dropout, training=self.training)

        out = weights @ v_rep  # [b, n_heads, seq, head_dim]

        # 7. Merge heads and project
        out = out.transpose(1, 2).contiguous().view(b, seq, -1)
        out = self.o_proj(out)

        if use_cache:
            return out, new_kv
        return out


class TransformerBlock(nn.Module):
    """
    Pre-norm Transformer block:
      x = x + GQA(RMSNorm(x))
      x = x + SwiGLU(RMSNorm(x))
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        ffn_hidden_dim: int,
        dropout: float = 0.0,
        norm: str = "rmsnorm",
        position: str = "rope",
        ffn: str = "swiglu",
    ):
        super().__init__()
        self.attn_norm = make_norm(norm, d_model)
        self.attention = GroupedQueryAttention(
            d_model, n_heads, n_kv_heads, dropout=dropout, use_rope=position == "rope"
        )
        self.ffn_norm = make_norm(norm, d_model)
        self.ffn = make_ffn(ffn, d_model, ffn_hidden_dim, dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]:
        normalized_x = self.attn_norm(x)

        if use_cache:
            attn_out, new_kv = self.attention(
                normalized_x,
                rope_cos,
                rope_sin,
                past_kv=past_kv,
                use_cache=True,
            )
        else:
            attn_out = self.attention(
                normalized_x,
                rope_cos,
                rope_sin,
                past_kv=None,
                use_cache=False,
            )
            new_kv = None

        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))

        if use_cache:
            return x, new_kv
        return x


class MiniLLM(nn.Module):
    """
    MiniLLaMA Language Model.
    Character-level decoder-only transformer with RoPE, GQA, SwiGLU, RMSNorm,
    and weight-tied embedding/output projection.
    """

    def __init__(
        self,
        vocab_size: int = 65,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 8,
        n_kv_heads: int = 2,
        ffn_hidden_dim: int = 680,
        max_seq_len: int = 256,
        dropout: float = 0.0,
        norm: str = "rmsnorm",
        position: str = "rope",
        ffn: str = "swiglu",
    ):
        super().__init__()
        if position not in ("rope", "learned"):
            raise ValueError(f"Unknown position encoding: {position}")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.ffn_hidden_dim = ffn_hidden_dim
        self.max_seq_len = max_seq_len
        self.dropout = dropout

        # Token embedding
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model) if position == "learned" else None

        # Transformer blocks
        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model, n_heads, n_kv_heads, ffn_hidden_dim, dropout=dropout,
                norm=norm, position=position, ffn=ffn,
            )
            for _ in range(n_layers)
        ])

        # Final normalization and LM head
        self.final_norm = make_norm(norm, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying: share token embedding and output head
        self.lm_head.weight = self.token_emb.weight

        # Precompute RoPE tables
        head_dim = d_model // n_heads
        rope_cos, rope_sin = precompute_rope_freqs(head_dim, max_seq_len)
        self.register_buffer("rope_cos", rope_cos)
        self.register_buffer("rope_sin", rope_sin)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, Optional[torch.Tensor]],
        Tuple[torch.Tensor, Optional[torch.Tensor], List[Tuple[torch.Tensor, torch.Tensor]]],
    ]:
        """
        Forward pass for MiniLLM.

        idx: [batch_size, seq_len] tensor of token indices.
        targets: Optional [batch_size, seq_len] tensor for cross-entropy loss.
        past_key_values: List of (k, v) tuples for each layer from previous steps.
        use_cache: If True, returns new_key_values for autoregressive generation.
        """
        b, seq_len = idx.shape

        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Input length {seq_len} exceeds max_seq_len {self.max_seq_len}. "
                "Crop the context to the last max_seq_len tokens first."
            )

        # Verify context length bounds with cache
        if past_key_values is not None:
            cached_len = past_key_values[0][0].shape[2]
            if cached_len + seq_len > self.max_seq_len:
                raise ValueError(
                    f"Sequence length {cached_len + seq_len} exceeds max_seq_len {self.max_seq_len}. "
                    "Use sliding-window context management before forward."
                )

        x = self.token_emb(idx)
        if self.pos_emb is not None:
            start = past_key_values[0][0].shape[2] if past_key_values is not None else 0
            x = x + self.pos_emb(torch.arange(start, start + seq_len, device=idx.device))

        new_key_values = [] if use_cache else None

        for layer_idx, layer in enumerate(self.layers):
            layer_past_kv = (
                past_key_values[layer_idx] if past_key_values is not None else None
            )

            if use_cache:
                x, new_kv = layer(
                    x,
                    self.rope_cos,
                    self.rope_sin,
                    past_kv=layer_past_kv,
                    use_cache=True,
                )
                new_key_values.append(new_kv)
            else:
                x = layer(
                    x,
                    self.rope_cos,
                    self.rope_sin,
                    past_kv=None,
                    use_cache=False,
                )

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )

        if use_cache:
            return logits, loss, new_key_values
        return logits, loss

    def get_num_params(self, non_embedding: bool = False) -> int:
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.token_emb.weight.numel()
        return n_params
