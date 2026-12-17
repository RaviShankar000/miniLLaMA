"""
Tests for the data split, learning-rate schedule, ablation variants and resume.
"""

import json

import pytest
import torch

from config import MiniLLaMAConfig
from evaluate import evaluate_split, get_data_splits
from model import MiniLLM
from train import learning_rate_at, train


def test_splits_cover_the_text_without_overlap():
    train_data, val, test, tok = get_data_splits()
    with open("shakespeare.txt", encoding="utf-8") as f:
        text = f.read()
    assert torch.equal(torch.cat([train_data, val, test]), torch.tensor(tok.encode(text)))
    assert (len(train_data), len(val), len(test)) == (1003854, 55770, 55770)


def test_learning_rate_schedule():
    c = MiniLLaMAConfig(training_steps=1000, warmup_steps=100)
    lrs = [learning_rate_at(s, c) for s in range(1000)]
    assert lrs[0] == pytest.approx(c.learning_rate / 100)
    assert max(lrs) == pytest.approx(c.learning_rate)
    assert lrs[-1] == pytest.approx(c.min_learning_rate)
    assert all(a >= b for a, b in zip(lrs[100:], lrs[101:]))


@pytest.mark.parametrize("change", [
    {"n_kv_heads": 8}, {"norm": "layernorm"}, {"position": "learned"}, {"ffn": "gelu"},
])
def test_ablation_variants_cache_matches_full_pass(change):
    torch.manual_seed(0)
    model = MiniLLM(**MiniLLaMAConfig(**change).model_dict()).eval()
    x = torch.randint(0, 65, (1, 20))
    with torch.no_grad():
        full, _ = model(x)
        _, _, past = model(x[:, :10], use_cache=True)
        for t in range(10, 20):
            step, _, past = model(x[:, t : t + 1], past_key_values=past, use_cache=True)
            assert torch.allclose(step[:, 0], full[:, t], atol=1e-4)


def test_resumed_run_matches_uninterrupted_run(tmp_path):
    def cfg(**kw):
        return MiniLLaMAConfig(
            d_model=32, n_layers=1, n_heads=4, n_kv_heads=2, ffn_hidden_dim=64, max_seq_len=32,
            dropout=0.1, batch_size=4, training_steps=6, warmup_steps=2, eval_interval=3,
            device="cpu", **kw,
        )

    text = tmp_path / "text.txt"
    with open("shakespeare.txt", encoding="utf-8") as f:
        text.write_text(f.read()[:20000])
    common = dict(plot_path=None, data_path=str(text))

    whole, _ = train(cfg(), output_checkpoint=str(tmp_path / "a.pt"), history_path=str(tmp_path / "a.json"), **common)

    # Same run, killed right after the first evaluation
    import train as train_module
    real_save, saves = train_module.save_checkpoint, []

    def save_then_die(path, **kw):
        real_save(path=path, **kw)
        saves.append(path)
        if path.endswith("_last.pt"):
            raise KeyboardInterrupt

    train_module.save_checkpoint = save_then_die
    try:
        with pytest.raises(KeyboardInterrupt):
            train(cfg(), output_checkpoint=str(tmp_path / "b.pt"), history_path=str(tmp_path / "b.json"), **common)
    finally:
        train_module.save_checkpoint = real_save
    resumed, _ = train(cfg(), resume_path=str(tmp_path / "b_last.pt"), output_checkpoint=str(tmp_path / "b.pt"),
                       history_path=str(tmp_path / "b.json"), **common)

    for p, q in zip(whole.parameters(), resumed.parameters()):
        assert torch.equal(p, q)
    assert json.loads((tmp_path / "a.json").read_text()) == json.loads((tmp_path / "b.json").read_text())


def test_evaluation_is_repeatable_and_restores_mode():
    _, val, _, _ = get_data_splits()
    model = MiniLLM(**MiniLLaMAConfig(n_layers=1).model_dict()).train()
    data = val[:2000]
    assert evaluate_split(model, data) == evaluate_split(model, data)
    assert model.training
