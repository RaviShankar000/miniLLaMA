"""
MiniLLaMA against Hugging Face's LLaMA with the same weights.
"""

import pytest
import torch

from config import MiniLLaMAConfig
from model import MiniLLM

pytest.importorskip("transformers")
from compare_hf import to_hugging_face


@pytest.mark.parametrize("n_kv_heads", [2, 8])
def test_same_scores_as_hugging_face(n_kv_heads):
    torch.manual_seed(0)
    model = MiniLLM(**MiniLLaMAConfig(n_kv_heads=n_kv_heads).model_dict()).eval()
    # Freshly initialised weights are tiny, which would make any two models
    # look alike, so scale them up first
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim == 2:
                p.mul_(3)
    x = torch.randint(0, 65, (2, 256))
    with torch.no_grad():
        ours, theirs = model(x)[0], to_hugging_face(model)(x).logits
    assert ours.std() > 0.1
    assert torch.allclose(ours, theirs, atol=1e-3 * ours.abs().max().item())
