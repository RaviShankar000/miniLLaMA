"""
Unit tests for MiniLLaMA checkpointing.
"""

import os
import pytest
import torch

from config import MiniLLaMAConfig
from model import MiniLLM
from checkpoint import save_checkpoint, load_checkpoint


def test_full_checkpoint_save_and_load(tmp_path):
    cfg = MiniLLaMAConfig()
    model = MiniLLM(**cfg.model_dict()).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    ckpt_path = str(tmp_path / "checkpoint.pt")
    save_checkpoint(
        path=ckpt_path,
        model=model,
        optimizer=opt,
        step=500,
        best_val_loss=1.62,
        train_losses=[2.0, 1.7, 1.5],
        val_losses=[2.1, 1.8, 1.62],
        config=cfg,
    )

    # Fresh model & optimizer
    fresh_model = MiniLLM(**cfg.model_dict()).eval()
    fresh_opt = torch.optim.AdamW(fresh_model.parameters(), lr=1e-4)

    info = load_checkpoint(ckpt_path, model=fresh_model, optimizer=fresh_opt)

    assert info["is_full_checkpoint"] is True
    assert info["step"] == 500
    assert info["best_val_loss"] == 1.62
    assert len(info["train_losses"]) == 3
    assert len(info["val_losses"]) == 3

    # Logit equivalence test
    test_input = torch.randint(0, cfg.vocab_size, (2, 20))
    with torch.no_grad():
        orig_logits, _ = model(test_input)
        loaded_logits, _ = fresh_model(test_input)

    diff = (orig_logits - loaded_logits).abs().max().item()
    assert diff == 0.0, f"Logit difference after load was {diff}"


def test_raw_state_dict_backward_compatibility(tmp_path):
    cfg = MiniLLaMAConfig()
    model = MiniLLM(**cfg.model_dict()).eval()

    # Save ONLY state_dict (like historical MiniLLaMA_best.pt)
    raw_path = str(tmp_path / "raw_best.pt")
    torch.save(model.state_dict(), raw_path)

    # Fresh model
    fresh_model = MiniLLM(**cfg.model_dict()).eval()
    info = load_checkpoint(raw_path, model=fresh_model)

    assert info["is_full_checkpoint"] is False

    test_input = torch.randint(0, cfg.vocab_size, (2, 20))
    with torch.no_grad():
        orig_logits, _ = model(test_input)
        loaded_logits, _ = fresh_model(test_input)

    diff = (orig_logits - loaded_logits).abs().max().item()
    assert diff == 0.0, f"Logit difference after loading raw state_dict was {diff}"
