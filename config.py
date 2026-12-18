"""
Configuration for MiniLLaMA model and training.
"""

import os
from dataclasses import dataclass, asdict
from typing import Dict, Any

# File locations, relative to this file so scripts work from any folder
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT, "data", "shakespeare.txt")
BEST_CHECKPOINT = os.path.join(ROOT, "checkpoints", "MiniLLaMA_best.pt")
RUN1_CHECKPOINT = os.path.join(ROOT, "checkpoints", "MiniLLaMA_500steps.pt")
LOSS_CURVE = os.path.join(ROOT, "assets", "loss_curve.png")


@dataclass
class MiniLLaMAConfig:
    # Model architecture parameters
    vocab_size: int = 65
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    n_kv_heads: int = 2
    ffn_hidden_dim: int = 680
    max_seq_len: int = 256
    dropout: float = 0.2

    # Swappable parts, used by ablation.py. The defaults are the LLaMA choices.
    norm: str = "rmsnorm"        # or "layernorm"
    position: str = "rope"       # or "learned"
    ffn: str = "swiglu"          # or "gelu"

    # Training hyperparameters
    learning_rate: float = 1e-3  # peak, reached after warmup
    min_learning_rate: float = 1e-4
    warmup_steps: int = 100
    batch_size: int = 64
    training_steps: int = 2000
    eval_interval: int = 250
    log_interval: int = 50
    seed: int = 1337
    device: str = "auto"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def model_dict(self) -> Dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "ffn_hidden_dim": self.ffn_hidden_dim,
            "max_seq_len": self.max_seq_len,
            "dropout": self.dropout,
            "norm": self.norm,
            "position": self.position,
            "ffn": self.ffn,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MiniLLaMAConfig":
        valid_keys = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        return cls(**filtered)


def get_default_config() -> MiniLLaMAConfig:
    return MiniLLaMAConfig()
