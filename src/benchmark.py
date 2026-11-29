"""Phase 6b: measure inference time per image (model step only, batch size 4)."""
import utils  # clears CUDA_VISIBLE_DEVICES=-1 for this process; must come first
from utils import load_config, resolve

import argparse
import json
import statistics
import time

import torch
from anomalib.engine import Engine
from lightning.pytorch.callbacks import Callback

from anomaly_detection import build_datamodule, build_model


class BatchTimer(Callback):
    def __init__(self):
        self.records = []  # (seconds, images_in_batch)
        self._t = None

    def on_predict_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._t = time.perf_counter()

    def on_predict_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.records.append((time.perf_counter() - self._t, int(batch.image.shape[0])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--passes", type=int, default=3)
    args = parser.parse_args()

    cfg = load_config()
    ckpt = resolve(cfg["paths"]["models"]) / "patchcore_bottle.ckpt"
    run_dir = resolve(cfg["paths"]["outputs"]) / "anomalib_runs"

    dm = build_datamodule(cfg)
    model = build_model(cfg)
    timer = BatchTimer()
    engine = Engine(default_root_dir=str(run_dir), accelerator=args.device, devices=1, callbacks=[timer])

    images = 0
    for _ in range(args.passes):
        batches = engine.predict(model=model, datamodule=dm, ckpt_path=str(ckpt), return_predictions=True)
        images = sum(len(b.image_path) for b in batches)

    per_image_ms = [1000 * s / n for s, n in timer.records[1:]]  # drop first batch (warm-up)
    result = {
        "device": torch.cuda.get_device_name(0) if args.device == "gpu" and torch.cuda.is_available() else "CPU",
        "batch_size": cfg["training"]["eval_batch_size"],
        "test_images": images,
        "passes": args.passes,
        "batches_timed": len(per_image_ms),
        "median_ms_per_image": round(statistics.median(per_image_ms), 2),
        "mean_ms_per_image": round(statistics.mean(per_image_ms), 2),
        "max_ms_per_image": round(max(per_image_ms), 2),
        "note": "model predict step per batch (excludes image file reading and checkpoint loading); "
                "first batch dropped as GPU warm-up",
    }
    name = "benchmark.json" if args.device == "gpu" else "benchmark_cpu.json"
    (resolve(cfg["paths"]["logs"]) / name).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()