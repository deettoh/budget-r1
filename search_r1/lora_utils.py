"""Torch-free helpers for LoRA adapter save and resume."""

import os
from typing import Mapping

_FSDP_PREFIX = "_fsdp_wrapped_module."
ADAPTER_WEIGHTS_FILE = "adapter_model.safetensors"
ADAPTER_CONFIG_FILE = "adapter_config.json"


def strip_fsdp_prefix(name: str) -> str:
    """Return the param name with the FSDP wrapper prefix removed."""
    return name.replace(_FSDP_PREFIX, "")


# hand-rolled so we skip peft loaders needing transformers>=4.50
def insert_adapter_name(
    state_dict: dict, adapter_name: str = "default"
) -> dict:
    """Return a new dict with adapter names restored in lora keys.

    Args:
        state_dict: Saved adapter weights, read but not mutated.
        adapter_name: Name to reinsert into each lora key. PEFT strips
            it on save, and plain load_state_dict needs it back.

    Returns:
        A new dict with the same values under restored key names.
    """
    renamed = {}
    for key, value in state_dict.items():
        for marker in ("lora_A", "lora_B"):
            suffix = f".{marker}.weight"
            if key.endswith(suffix):
                key = (key[:-len(suffix)]
                       + f".{marker}.{adapter_name}.weight")
                break
        renamed[key] = value
    return renamed


def resolve_adapter_path(
    lora_config: Mapping[str, object] | None,
) -> str | None:
    """Return a validated adapter dir to resume from, else None.

    Args:
        lora_config: The lora config block, or None when absent.

    Returns:
        The expanded adapter directory, or None when no path is set.

    Raises:
        TypeError: If adapter_path is set but is not a string.
        FileNotFoundError: If a path is configured but its adapter
            files are missing.
    """
    if not lora_config:
        return None
    path = lora_config.get("adapter_path", None)
    if not path:
        return None
    if not isinstance(path, str):
        raise TypeError(
            f"lora.adapter_path must be a string, got {path!r}")
    path = os.path.expanduser(path)
    required = (ADAPTER_WEIGHTS_FILE, ADAPTER_CONFIG_FILE)
    missing = [
        name for name in required
        if not os.path.exists(os.path.join(path, name))
    ]
    if missing:
        raise FileNotFoundError(
            f"lora.adapter_path={path} missing: {', '.join(missing)}")
    return path
