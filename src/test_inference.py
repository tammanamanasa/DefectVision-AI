"""Check: single-image inference must reproduce the batch test results."""
import pandas as pd

from inference import DefectDetector
from utils import load_config, resolve

cfg = load_config()
root = resolve(cfg["dataset"]["root"]) / cfg["dataset"]["category"] / "test"
saved = pd.read_csv(resolve(cfg["paths"]["outputs"]) / "test_results.csv").set_index("image_name")

detector = DefectDetector(cfg)
for name in ["good/000.png", "contamination/000.png", "broken_large/000.png"]:
    r = detector.predict_path(root / name)
    print(f"{name:24s} single-image score={r['score']:.4f}  saved score={saved.loc[name, 'anomaly_score']:.4f}"
          f"  predicted={'defective' if r['is_defective'] else 'normal':9s}"
          f"  saved={saved.loc[name, 'predicted_label']:9s}  time={r['seconds']:.2f}s"
          f"  map={r['anomaly_map'].shape}  mask_pixels={int(r['pred_mask'].sum())}")
print("\nCheck finished.")