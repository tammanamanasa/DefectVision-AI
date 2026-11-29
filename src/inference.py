"""Single-image inference for the Streamlit app (and for command-line checks)."""
import utils  # clears CUDA_VISIBLE_DEVICES=-1 for this process; must come first
from utils import load_config, resolve

import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from torchvision.transforms import v2
from anomalib.engine import Engine

from anomaly_detection import build_model


class DefectDetector:
    """Loads the trained PatchCore model and predicts on one image at a time."""

    def __init__(self, cfg=None):
        self.cfg = cfg or load_config()
        self.ckpt = resolve(self.cfg["paths"]["models"]) / "patchcore_bottle.ckpt"
        if not self.ckpt.exists():
            raise FileNotFoundError(f"Trained model not found: {self.ckpt}. Run src/train.py first.")
        self.model = build_model(self.cfg)
        self.engine = Engine(
            default_root_dir=str(resolve(self.cfg["paths"]["outputs"]) / "anomalib_runs"),
            accelerator="auto", devices=1,
        )
        size = self.cfg["preprocessing"]["resize"]
        crop = self.cfg["preprocessing"]["center_crop"]
        self._geometry = v2.Compose([v2.Resize((size, size), antialias=True), v2.CenterCrop((crop, crop))])

        # One colour scale shared with the test-set figures, so heatmaps look comparable.
        self.scale = None
        npz = resolve(self.cfg["paths"]["outputs"]) / "raw_predictions.npz"
        if npz.exists():
            amap = np.load(npz)["anomaly_map"]
            self.scale = (float(amap.min()), float(amap.max()))

    def predict_path(self, image_path):
        image_path = Path(image_path)
        start = time.perf_counter()
        batches = self.engine.predict(
            model=self.model, data_path=str(image_path),
            ckpt_path=str(self.ckpt), return_predictions=True,
        )
        seconds = time.perf_counter() - start
        batch = batches[0]

        amap = batch.anomaly_map[0].detach().cpu().numpy().astype(np.float32)
        mask = batch.pred_mask[0].detach().cpu().numpy().astype(bool)
        image = np.array(self._geometry(Image.open(image_path).convert("RGB")))
        return {
            "score": float(batch.pred_score[0]),
            "is_defective": bool(batch.pred_label[0]),
            "image": image,
            "anomaly_map": amap,
            "pred_mask": mask,
            "heatmap": self.heatmap_overlay(image, amap),
            "boundary": self.boundary_overlay(image, mask),
            "seconds": seconds,
        }

    def heatmap_overlay(self, image, amap):
        lo, hi = self.scale or (float(amap.min()), float(amap.max()))
        norm = np.clip((amap - lo) / (hi - lo + 1e-12), 0, 1)
        heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        return cv2.addWeighted(image, 0.55, heat, 0.45, 0)

    @staticmethod
    def boundary_overlay(image, mask):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = image.copy()
        cv2.drawContours(out, contours, -1, (255, 0, 0), 2)
        return out