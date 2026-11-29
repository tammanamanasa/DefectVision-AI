"""Phase 3 check: config, device, datamodule, model, and preprocessing."""
from pathlib import Path

import numpy as np
from PIL import Image

from utils import device_info, load_config, resolve
from preprocessing import preprocess_image, preprocess_mask
from anomaly_detection import build_datamodule, build_model

cfg = load_config()
print("Device:", device_info())

dm = build_datamodule(cfg)
dm.prepare_data()
dm.setup()
print("Train images:", len(dm.train_data), "(expected 209)")
print("Test images :", len(dm.test_data), "(expected 83)")

model = build_model(cfg)
print("Model:", type(model).__name__)
print("Pre-processor:", model.pre_processor)

root = resolve(cfg["dataset"]["root"]) / cfg["dataset"]["category"]
img_path = sorted((root / "test" / "broken_large").glob("*.png"))[0]
mask_path = root / "ground_truth" / "broken_large" / f"{img_path.stem}_mask.png"
img = preprocess_image(Image.open(img_path), cfg)
mask = preprocess_mask(Image.open(mask_path), cfg)
print("Sample:", img_path.name)
print("Image tensor:", tuple(img.shape), "min/max", round(float(img.min()), 2), round(float(img.max()), 2))
print("Mask:", mask.shape, "values", np.unique(mask).tolist(), "defect pixels", int(mask.sum()))
print("\nPhase 3 setup check finished.")