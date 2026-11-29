"""Look at what Anomalib 2.7.1 returns from predict() (read-only on the model)."""
import utils  # clears CUDA_VISIBLE_DEVICES=-1 for this process; must come first
from utils import load_config, resolve

from pathlib import Path

import torch
from anomalib.engine import Engine

from anomaly_detection import build_datamodule, build_model

cfg = load_config()
ckpt = resolve(cfg["paths"]["models"]) / "patchcore_bottle.ckpt"
run_dir = resolve(cfg["paths"]["outputs"]) / "anomalib_runs"

dm = build_datamodule(cfg)
model = build_model(cfg)
engine = Engine(default_root_dir=str(run_dir), accelerator="auto", devices=1)
preds = engine.predict(model=model, datamodule=dm, ckpt_path=str(ckpt), return_predictions=True)

lines = []
lines.append(f"predict() returned: {type(preds).__name__}, length {len(preds)}")
first = preds[0]
lines.append(f"first element type: {type(first).__name__}")
names = getattr(first, "__dataclass_fields__", None)
names = list(names) if names else [n for n in dir(first) if not n.startswith("_")]
lines.append("")
for name in names:
    try:
        value = getattr(first, name)
    except Exception as exc:
        lines.append(f"{name}: (error {type(exc).__name__})")
        continue
    if torch.is_tensor(value):
        lines.append(f"{name}: tensor shape={tuple(value.shape)} dtype={value.dtype}")
    elif isinstance(value, (list, tuple)):
        sample = value[0] if len(value) else None
        lines.append(f"{name}: {type(value).__name__} len={len(value)} first={str(sample)[:80]}")
    else:
        lines.append(f"{name}: {type(value).__name__} = {str(value)[:80]}")

out = resolve(cfg["paths"]["logs"]) / "prediction_api.txt"
out.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
print("Saved to:", out)