"""Locate and select checkpoints and restore training state."""

import os
import re
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from torch.optim import Optimizer
    from torch.optim.lr_scheduler import LRScheduler

_STEP_DIR = re.compile(r"^global_step_(\d+)$")
_OPTIM_FILE = "optim_state.pt"


def find_latest_checkpoint(actor_dir: str) -> Optional[tuple[str, int]]:
    """Return (path, step) of the highest global_step_N, else None."""
    if not os.path.isdir(actor_dir):
        return None
    best_step = -1
    best_path = None
    for name in os.listdir(actor_dir):
        match = _STEP_DIR.match(name)
        if match is None:
            continue
        path = os.path.join(actor_dir, name)
        step = int(match.group(1))
        if step > best_step and os.path.isdir(path):
            best_step = step
            best_path = path
    if best_path is None:
        return None
    return best_path, best_step


def is_new_best(current: float, previous: Optional[float]) -> bool:
    """Return True unless current is below the previous best."""
    return previous is None or current >= previous


def save_optimizer_state(
    optimizer: "Optimizer",
    lr_scheduler: Optional["LRScheduler"],
    directory: str,
) -> None:
    """Save optimizer and scheduler state into directory.

    Args:
        optimizer: Optimizer to save.
        lr_scheduler: Scheduler to save.
        directory: Checkpoint directory receiving the state file.
    """
    import torch

    state = {
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": (
            lr_scheduler.state_dict() if lr_scheduler is not None else None
        ),
    }
    torch.save(state, os.path.join(directory, _OPTIM_FILE))


def load_optimizer_state(
    optimizer: "Optimizer",
    lr_scheduler: Optional["LRScheduler"],
    directory: str,
) -> bool:
    """Restore optimizer and scheduler state and return True if loaded.

    Args:
        optimizer: Optimizer to load state into.
        lr_scheduler: Scheduler to load state into.
        directory: Checkpoint directory holding the state file.

    Returns:
        False when the directory doesn't hold the state file.
    """
    import torch

    path = os.path.join(directory, _OPTIM_FILE)
    if not os.path.exists(path):
        return False
    # weights_only rejects the param_groups, so load our own ckpt fully
    state = torch.load(path, map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    if lr_scheduler is not None and state.get("lr_scheduler") is not None:
        lr_scheduler.load_state_dict(state["lr_scheduler"])
    return True
