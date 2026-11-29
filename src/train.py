"""Train PatchCore on the real MVTec AD bottle 'good' training images.

Builds the memory bank (feature extraction -> greedy coreset sampling) and
saves the model checkpoint + a training log. Nothing outside this project
folder is touched.
"""
import argparse
import json
import shutil
import time
from datetime import datetime

import utils  # clears CUDA_VISIBLE_DEVICES=-1 for this process; must come first
from utils import device_info, load_config, resolve

import torch
from anomalib.engine import Engine

from anomaly_detection import build_datamodule, build_model


def run_training(cfg, accelerator, run_dir):
    dm = build_datamodule(cfg)
    model = build_model(cfg)
    engine = Engine(default_root_dir=str(run_dir), accelerator=accelerator, devices=1)
    start = time.time()
    engine.fit(model=model, datamodule=dm)
    return engine, model, time.time() - start


def find_checkpoint(engine, run_dir):
    path = getattr(engine, "best_model_path", None)
    if path:
        return path
    ckpts = sorted(run_dir.rglob("*.ckpt"), key=lambda p: p.stat().st_mtime)
    return str(ckpts[-1]) if ckpts else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    models_dir = resolve(cfg["paths"]["models"])
    logs_dir = resolve(cfg["paths"]["logs"])
    run_dir = resolve(cfg["paths"]["outputs"]) / "anomalib_runs"
    models_dir.mkdir(exist_ok=True)
    logs_dir.mkdir(exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    final_ckpt = models_dir / "patchcore_bottle.ckpt"
    if final_ckpt.exists() and not args.overwrite:
        print(f"STOP: {final_ckpt} already exists. Re-run with --overwrite to replace it.")
        raise SystemExit(1)

    info = device_info()
    print("Device:", info)
    accelerator = {"auto": "auto", "gpu": "gpu", "cpu": "cpu"}[args.device]
    used = "cpu" if (accelerator == "cpu" or info["device"] == "cpu") else "gpu"

    try:
        engine, model, seconds = run_training(cfg, accelerator, run_dir)
    except (RuntimeError, torch.cuda.OutOfMemoryError) as exc:
        if "out of memory" not in str(exc).lower() or accelerator == "cpu":
            raise
        print("\nGPU ran out of memory (4 GB limit). Retrying on CPU - this is slower but works.\n")
        torch.cuda.empty_cache()
        used = "cpu (fallback after GPU out-of-memory)"
        engine, model, seconds = run_training(cfg, "cpu", run_dir)

    ckpt = find_checkpoint(engine, run_dir)
    if not ckpt:
        print("ERROR: training finished but no checkpoint was found.")
        raise SystemExit(1)
    shutil.copy2(ckpt, final_ckpt)

    bank_shape = None
    try:
        bank = model.model.memory_bank
        bank_shape = list(bank.shape)
    except Exception as exc:
        print("(memory bank shape not readable:", type(exc).__name__, ")")

    peak = None
    if torch.cuda.is_available():
        peak = round(torch.cuda.max_memory_allocated() / 1024**3, 2)

    log = {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "trained_on": used,
        "training_seconds": round(seconds, 1),
        "train_images": 209,
        "memory_bank_shape": bank_shape,
        "peak_gpu_memory_gb": peak,
        "checkpoint": str(final_ckpt),
        "config_model": cfg["model"],
        "config_training": cfg["training"],
    }
    (logs_dir / "training_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(json.dumps(log, indent=2))
    print("\nTraining finished. Model saved to:", final_ckpt)


if __name__ == "__main__":
    main()