"""
Checkpoint management for MiniLLaMA.
Supports saving/loading full training checkpoints as well as raw model state_dicts.
"""

from typing import Dict, Any, Optional, Tuple, Union
import os
import torch


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    step: int = 0,
    best_val_loss: float = float("inf"),
    train_losses: Optional[list] = None,
    val_losses: Optional[list] = None,
    config: Optional[Union[Dict[str, Any], Any]] = None,
    training_config: Optional[Union[Dict[str, Any], Any]] = None,
    rng_state: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Save a full, resumable training checkpoint.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    config_dict = (
        config.to_dict()
        if hasattr(config, "to_dict")
        else (dict(config) if config is not None else {})
    )
    train_cfg_dict = (
        training_config.to_dict()
        if hasattr(training_config, "to_dict")
        else (dict(training_config) if training_config is not None else {})
    )

    checkpoint_data = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "step": step,
        "best_val_loss": best_val_loss,
        "train_losses": train_losses if train_losses is not None else [],
        "val_losses": val_losses if val_losses is not None else [],
        "config": config_dict,
        "training_config": train_cfg_dict,
        "rng_state": rng_state if rng_state is not None else torch.get_rng_state(),
    }

    torch.save(checkpoint_data, path)
    return path


def load_checkpoint(
    path: str,
    model: Optional[torch.nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Load a checkpoint. Supports both:
    1. Full checkpoint dictionaries (with model_state_dict, optimizer_state_dict, etc.)
    2. Raw PyTorch state_dict OrderedDicts (e.g. historical MiniLLaMA_best.pt).

    Returns a dict with:
        model: model with loaded weights (if model was provided)
        optimizer: optimizer with loaded state (if optimizer was provided and available)
        step: int
        best_val_loss: float
        train_losses: list
        val_losses: list
        config: dict
        training_config: dict
        is_full_checkpoint: bool
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found at: {path}")

    # weights_only=True still handles the metadata (dicts, lists, numbers)
    # and refuses to run arbitrary pickled code from untrusted files
    checkpoint = torch.load(path, map_location=device, weights_only=True)

    is_full = isinstance(checkpoint, dict) and "model_state_dict" in checkpoint

    if is_full:
        state_dict = checkpoint["model_state_dict"]
        step = checkpoint.get("step", 0)
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        train_losses = checkpoint.get("train_losses", [])
        val_losses = checkpoint.get("val_losses", [])
        config = checkpoint.get("config", {})
        training_config = checkpoint.get("training_config", {})
        opt_state = checkpoint.get("optimizer_state_dict", None)
        rng_state = checkpoint.get("rng_state", None)

        if optimizer is not None and opt_state is not None:
            optimizer.load_state_dict(opt_state)
    else:
        # Raw state_dict
        state_dict = checkpoint
        step = 0
        best_val_loss = float("inf")
        train_losses = []
        val_losses = []
        config = {}
        training_config = {}
        rng_state = None

    if model is not None:
        model.load_state_dict(state_dict)
        model.to(device)

    return {
        "model": model,
        "optimizer": optimizer,
        "step": step,
        "best_val_loss": best_val_loss,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "config": config,
        "training_config": training_config,
        "rng_state": rng_state,
        "is_full_checkpoint": is_full,
        "raw_checkpoint": checkpoint,
    }
