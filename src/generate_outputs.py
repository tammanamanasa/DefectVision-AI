"""Phase 5b: heatmaps, defect boundaries, and four-panel figures for every test image."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
import numpy as np
from PIL import Image
from torchvision.transforms import v2

from utils import load_config, resolve

cfg = load_config()
out_dir = resolve(cfg["paths"]["outputs"])
heat_dir = resolve(cfg["paths"]["heatmaps"])
panel_dir = out_dir / "four_panel"
boundary_dir = out_dir / "boundaries"

data = np.load(out_dir / "raw_predictions.npz")
paths = data["image_paths"]
scores = data["scores"]
gt_label = data["gt_label"]
pred_label = data["pred_label"]
amap = data["anomaly_map"]
gt_mask = data["gt_mask"]
pred_mask = data["pred_mask"]

# Same geometry as the model input (resize 256 -> center crop 224), without normalisation.
geometry = v2.Compose([
    v2.Resize((cfg["preprocessing"]["resize"],) * 2, antialias=True),
    v2.CenterCrop((cfg["preprocessing"]["center_crop"],) * 2),
])

# One colour scale for ALL images, so heatmap colours are comparable between images.
lo, hi = float(amap.min()), float(amap.max())

for i, p in enumerate(paths):
    p = Path(p)
    cls = p.parent.name
    img = np.array(geometry(Image.open(p).convert("RGB")))

    norm = np.clip((amap[i] - lo) / (hi - lo + 1e-12), 0, 1)
    heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img, 0.55, heat, 0.45, 0)

    contours, _ = cv2.findContours(pred_mask[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boundary = img.copy()
    cv2.drawContours(boundary, contours, -1, (255, 0, 0), 2)

    for folder, array, suffix in ((heat_dir, overlay, "heatmap"), (boundary_dir, boundary, "boundary")):
        (folder / cls).mkdir(parents=True, exist_ok=True)
        Image.fromarray(array).save(folder / cls / f"{p.stem}_{suffix}.png")

    actual = "defective" if gt_label[i] else "normal"
    pred = "defective" if pred_label[i] else "normal"
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), facecolor="white")
    panels = [
        ("Input Image", img, None),
        ("Ground Truth", gt_mask[i].astype(np.uint8) * 255, "gray"),
        ("Anomaly Heatmap", overlay, None),
        ("Predicted Defect Boundary", boundary, None),
    ]
    for ax, (title, arr, cmap) in zip(axes, panels):
        ax.imshow(arr, cmap=cmap, vmin=0 if cmap else None, vmax=255 if cmap else None)
        ax.set_title(title, fontsize=11, color="#1f3a5f")
        ax.axis("off")
    color = "#2e7d32" if actual == pred else "#c62828"
    fig.suptitle(f"{cls}/{p.name}   |   actual: {actual}   |   predicted: {pred}   |   score: {scores[i]:.4f}",
                 fontsize=11, color=color)
    fig.tight_layout()
    (panel_dir / cls).mkdir(parents=True, exist_ok=True)
    fig.savefig(panel_dir / cls / f"{p.stem}_panel.png", dpi=110, facecolor="white")
    plt.close(fig)

print(f"Done. {len(paths)} images processed.")
print("Four-panel figures:", panel_dir)
print("Heatmaps          :", heat_dir)
print("Boundaries        :", boundary_dir)