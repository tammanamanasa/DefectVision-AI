"""Shared helpers: project paths, config loading, device info."""
import os

# The GPU was hidden on this laptop by CUDA_VISIBLE_DEVICES=-1.
# Clear it for THIS process only (nothing system-wide is changed).
# This must run before torch initialises CUDA.
if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    del os.environ["CUDA_VISIBLE_DEVICES"]

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(relative_path):
    """Turn a path from config.yaml into an absolute path inside the project."""
    return (PROJECT_ROOT / relative_path).resolve()


def device_info():
    import torch

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return {
            "device": "cuda",
            "name": props.name,
            "vram_gb": round(props.total_memory / 1024**3, 2),
        }
    return {"device": "cpu", "name": "CPU fallback", "vram_gb": None}