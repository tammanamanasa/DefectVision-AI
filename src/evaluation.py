"""Phase 6: compute real evaluation metrics from the saved test predictions."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)

from utils import load_config, resolve

cfg = load_config()
out_dir = resolve(cfg["paths"]["outputs"])
logs_dir = resolve(cfg["paths"]["logs"])
eval_dir = out_dir / "evaluation"
eval_dir.mkdir(parents=True, exist_ok=True)

data = np.load(out_dir / "raw_predictions.npz")
paths = data["image_paths"]
scores = data["scores"].astype(np.float64)
y = data["gt_label"].astype(int)
yhat = data["pred_label"].astype(int)
amap = data["anomaly_map"]
gt = data["gt_mask"].astype(bool)
pm = data["pred_mask"].astype(bool)
classes = np.array([Path(p).parent.name for p in paths])


def safe_div(a, b):
    return float(a / b) if b else None


def pixel_metrics(g, p, a):
    tp = int(np.logical_and(p, g).sum())
    fp = int(np.logical_and(p, ~g).sum())
    fn = int(np.logical_and(~p, g).sum())
    can_auroc = 0 < g.sum() < g.size
    return {
        "pixel_auroc": float(roc_auc_score(g.ravel(), a.ravel())) if can_auroc else None,
        "pixel_precision": safe_div(tp, tp + fp),
        "pixel_recall": safe_div(tp, tp + fn),
        "pixel_f1": safe_div(2 * tp, 2 * tp + fp + fn),
        "pixel_iou": safe_div(tp, tp + fp + fn),
    }


def fmt(v, digits=4):
    return "n/a" if v is None else f"{v:.{digits}f}"


# ---------- image level ----------
cm = confusion_matrix(y, yhat, labels=[0, 1])
tn, fp, fn, tp = [int(v) for v in cm.ravel()]
image_metrics = {
    "image_auroc": float(roc_auc_score(y, scores)),
    "image_f1": float(f1_score(y, yhat)),
    "image_precision": float(precision_score(y, yhat, zero_division=0)),
    "image_recall": float(recall_score(y, yhat, zero_division=0)),
    "image_accuracy": float(accuracy_score(y, yhat)),
    "true_negative": tn, "false_positive": fp, "false_negative": fn, "true_positive": tp,
}

# ---------- pixel level (all test images pooled) ----------
pix = pixel_metrics(gt, pm, amap)

# ---------- per class ----------
rows = []
for c in ["good", "broken_large", "broken_small", "contamination"]:
    idx = classes == c
    row = {"defect_type": c, "images": int(idx.sum()),
           "correct": int((y[idx] == yhat[idx]).sum()),
           "mean_score": round(float(scores[idx].mean()), 4)}
    row["image_accuracy"] = round(row["correct"] / row["images"], 4)
    if c != "good":
        for k, v in pixel_metrics(gt[idx], pm[idx], amap[idx]).items():
            row[k] = None if v is None else round(v, 4)
    rows.append(row)
per_class = pd.DataFrame(rows)
per_class.to_csv(eval_dir / "per_class_summary.csv", index=False)

# ---------- timing (from benchmark.py, if it has been run) ----------
bench_path = logs_dir / "benchmark.json"
bench = json.loads(bench_path.read_text()) if bench_path.exists() else None

metrics = {"image_level": image_metrics, "pixel_level": pix, "benchmark": bench}
(eval_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
pd.DataFrame(cm, index=["actual_normal", "actual_defective"],
             columns=["pred_normal", "pred_defective"]).to_csv(eval_dir / "confusion_matrix.csv")

# ---------- charts ----------
fig, ax = plt.subplots(figsize=(4.8, 4.2), facecolor="white")
ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1]); ax.set_xticklabels(["Normal", "Defective"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["Normal", "Defective"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
for i in range(2):
    for j in range(2):
        ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=16,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_title("Confusion Matrix (image level)", color="#1f3a5f")
fig.tight_layout(); fig.savefig(eval_dir / "confusion_matrix.png", dpi=130); plt.close(fig)

fpr, tpr, _ = roc_curve(y, scores)
fig, ax = plt.subplots(figsize=(4.8, 4.2), facecolor="white")
ax.plot(fpr, tpr, color="#2a6fb0", lw=2, label=f"AUROC = {image_metrics['image_auroc']:.4f}")
ax.plot([0, 1], [0, 1], "--", color="#9aa5b1")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_title("Image-level ROC curve", color="#1f3a5f"); ax.legend(loc="lower right")
fig.tight_layout(); fig.savefig(eval_dir / "roc_curve.png", dpi=130); plt.close(fig)

rng = np.random.default_rng(0)  # jitter is for display only
order = ["good", "broken_large", "broken_small", "contamination"]
fig, ax = plt.subplots(figsize=(7, 4.2), facecolor="white")
for k, c in enumerate(order):
    s = scores[classes == c]
    ax.scatter(k + rng.uniform(-0.15, 0.15, len(s)), s, s=26, alpha=0.85,
               color="#2e7d32" if c == "good" else "#2a6fb0")
ax.axhline(0.5, ls="--", color="#c62828", lw=1)
ax.text(3.45, 0.505, "decision threshold (0.5 after normalisation)", ha="right", fontsize=8, color="#c62828")
ax.set_xticks(range(len(order))); ax.set_xticklabels(order)
ax.set_ylabel("Image anomaly score"); ax.set_title("Score distribution by class", color="#1f3a5f")
fig.tight_layout(); fig.savefig(eval_dir / "score_distribution.png", dpi=130); plt.close(fig)

# ---------- written report ----------
timing_line = ("Not measured yet - run src/benchmark.py." if bench is None else
               f"{bench['median_ms_per_image']:.1f} ms per image (median), device: {bench['device']}, "
               f"batch size {bench['batch_size']}. See notes below.")
md = f"""# Evaluation Report - Visual Defect Detection (MVTec AD, bottle)

All numbers below were computed by `src/evaluation.py` from the real predictions of our own
trained PatchCore model (Anomalib 2.7.1, WideResNet-50-2, 209 normal training images, 83 test images).

## Our own experimental results

| Metric | Value |
|---|---:|
| Image-level AUROC | {fmt(image_metrics['image_auroc'])} |
| Image-level F1 | {fmt(image_metrics['image_f1'])} |
| Image-level precision | {fmt(image_metrics['image_precision'])} |
| Image-level recall | {fmt(image_metrics['image_recall'])} |
| Image-level accuracy | {fmt(image_metrics['image_accuracy'])} |
| Pixel-level AUROC | {fmt(pix['pixel_auroc'])} |
| Pixel-level precision | {fmt(pix['pixel_precision'])} |
| Pixel-level recall | {fmt(pix['pixel_recall'])} |
| Pixel-level F1 | {fmt(pix['pixel_f1'])} |
| Pixel-level IoU | {fmt(pix['pixel_iou'])} |
| Inference time | {timing_line} |

Confusion matrix (rows = actual, columns = predicted): TN={tn}, FP={fp}, FN={fn}, TP={tp}.

## Per-class summary

{per_class.to_markdown(index=False)}

## Published benchmark (reference only)

Not included in this auto-generated file. Published numbers come from other people's experiments and
must be added separately with a citation, and kept apart from the table above.

## Important notes (please read)

- **Threshold caveat.** Anomalib's default sets the decision threshold using the same images used for
  testing (`val_split_mode = same_as_test`). Metrics that depend on a threshold (predicted labels,
  F1, precision, recall, accuracy, pixel precision/recall/F1/IoU) can therefore be somewhat optimistic.
  The AUROC values do not depend on a threshold.
- **AUROC source.** AUROC was computed from Anomalib's normalised scores and maps. Normalisation keeps
  the ranking, but values are clipped at 1.0, which can create ties; pixel AUROC may differ slightly
  from a value computed on raw scores.
- **Pixel metrics** pool all 83 test images (224x224 after center crop), including normal images.
- **Small test set.** Only 83 images (20 normal, 63 defective); one image changes the percentages a lot.
"""
(eval_dir / "evaluation_report.md").write_text(md, encoding="utf-8")

print(json.dumps({"image_level": image_metrics, "pixel_level": pix}, indent=2))
print("\nPer-class summary:")
print(per_class.to_string(index=False))
print("\nSaved to:", eval_dir)