"""
Unit tests for MiniLLaMA model architecture.
"""

import pytest
import torch
import torch.nn.functional as F

from config import MiniLLaMAConfig
from model import MiniLLM, RMSNorm, SwiGLU, GroupedQueryAttention, TransformerBlock


def test_model_construction():
    cfg = MiniLLaMAConfig()
    model = MiniLLM(**cfg.model_dict())
    assert model is not None
    assert len(model.layers) == cfg.n_layers
    assert model.token_emb.weight.shape == (cfg.vocab_size, cfg.d_model)
    assert model.lm_head.weight.shape == (cfg.vocab_size, cfg.d_model)
    # Check weight tying
    assert model.lm_head.weight.data_ptr() == model.token_emb.weight.data_ptr()


def test_parameter_count():
    cfg = MiniLLaMAConfig()
    model = MiniLLM(**cfg.model_dict())
    total_params = model.get_num_params()
    # 2.76M parameters (2,763,264)
    assert total_params == 2763264


def test_forward_pass_shapes():
    cfg = MiniLLaMAConfig()
    model = MiniLLM(**cfg.model_dict())
    model.eval()

    batch_size = 2
    seq_len = 16
    x = torch.randint(0, cfg.vocab_size, (batch_size, seq_len))

    logits, loss = model(x)
    assert logits.shape == (batch_size, seq_len, cfg.vocab_size)
    assert loss is None


def test_loss_calculation():
    cfg = MiniLLaMAConfig()
    model = MiniLLM(**cfg.model_dict())
    model.train()

    batch_size = 2
    seq_len = 16
    x = torch.randint(0, cfg.vocab_size, (batch_size, seq_len))
    y = torch.randint(0, cfg.vocab_size, (batch_size, seq_len))

    logits, loss = model(x, targets=y)
    assert loss is not None
    assert loss.item() > 0
    assert not torch.isnan(loss)


def test_rmsnorm():
    norm = RMSNorm(256)
    x = torch.randn(2, 16, 256)
    out = norm(x)
    assert out.shape == x.shape
    rms = torch.sqrt(out.pow(2).mean(-1))
    # With unit scale weights, RMS of output is approximately 1
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-2)


def test_swiglu():
    swiglu = SwiGLU(d_model=256, hidden_dim=680)
    x = torch.randn(2, 16, 256)
    out = swiglu(x)
    assert out.shape == (2, 16, 256)
