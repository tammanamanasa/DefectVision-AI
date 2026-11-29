"""Phase 5a: run the trained PatchCore model on all test images.

Saves raw predictions (scores, heatmaps, masks) and a results CSV.
Nothing here changes the trained model.
"""
import utils  # clears CUDA_VISIBLE_DEVICES=-1 for this process; must come first
from utils import load_config, resolve

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from anomalib.engine import Engine

from anomaly_detection import build_datamodule, build_model


def cat(batches, name, like=None):
    parts = []
    for b in batches:
        v = getattr(b, name)
        if v is None:
            v = torch.zeros_like(like(b))
        parts.append(v.detach().cpu())
    return torch.cat(parts)


def main():
    cfg = load_config()
    ckpt = resolve(cfg["paths"]["models"]) / "patchcore_bottle.ckpt"
    out_dir = resolve(cfg["paths"]["outputs"])
    run_dir = out_dir / "anomalib_runs"
    if not ckpt.exists():
        print("STOP: trained model not found:", ckpt)
        raise SystemExit(1)

    dm = build_datamodule(cfg)
    model = build_model(cfg)
    engine = Engine(default_root_dir=str(run_dir), accelerator="auto", devices=1)

    start = time.time()
    batches = engine.predict(model=model, datamodule=dm, ckpt_path=str(ckpt), return_predictions=True)
    elapsed = time.time() - start

    anomaly_map = cat(batches, "anomaly_map")
    scores = cat(batches, "pred_score").numpy()
    gt_label = cat(batches, "gt_label").numpy().astype(bool)
    pred_label = cat(batches, "pred_label").numpy().astype(bool)
    gt_mask = cat(batches, "gt_mask", like=lambda b: b.anomaly_map).numpy().astype(bool)
    pred_mask = cat(batches, "pred_mask", like=lambda b: b.anomaly_map).numpy().astype(bool)
    anomaly_map = anomaly_map.numpy()
    image_paths = [p for b in batches for p in b.image_path]
    n = len(image_paths)

    np.savez_compressed(
        out_dir / "raw_predictions.npz",
        image_paths=np.array(image_paths), scores=scores, gt_label=gt_label,
        pred_label=pred_label, anomaly_map=anomaly_map, gt_mask=gt_mask, pred_mask=pred_mask,
    )

    rows = []
    for i, p in enumerate(image_paths):
        p = Path(p)
        rows.append({
            "image_name": f"{p.parent.name}/{p.name}",
            "defect_type": p.parent.name,
            "actual_label": "defective" if gt_label[i] else "normal",
            "predicted_label": "defective" if pred_label[i] else "normal",
            "anomaly_score": float(scores[i]),
            "correct": bool(gt_label[i] == pred_label[i]),
            "gt_defect_pixels": int(gt_mask[i].sum()),
            "pred_defect_pixels": int(pred_mask[i].sum()),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "test_results.csv", index=False)

    # Sanity check: the label from the dataset must agree with the folder name.
    folder_says_defect = (df["defect_type"] != "good").to_numpy()
    if not np.array_equal(folder_says_defect, gt_label):
        print("WARNING: dataset labels and folder names disagree - tell me about this.")

    info = {
        "images_tested": n,
        "predict_wallclock_seconds": round(elapsed, 2),
        "predict_seconds_per_image_end_to_end": round(elapsed / n, 4),
        "timing_note": "includes data loading, batch size 4, and first-batch GPU warm-up; "
                       "not a pure model-only timing",
    }
    (resolve(cfg["paths"]["logs"]) / "test_run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    print(json.dumps(info, indent=2))
    print("\nScores per class (real model output):")
    print(df.groupby("defect_type")["anomaly_score"].agg(["count", "min", "mean", "max"]).round(4))
    print("\nPredicted label per class:")
    print(pd.crosstab(df["defect_type"], df["predicted_label"]))
    print("\nSaved:", out_dir / "test_results.csv")
    print("Saved:", out_dir / "raw_predictions.npz")


if __name__ == "__main__":
    main()