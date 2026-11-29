"""Validate the real MVTec AD 'bottle' dataset (read-only: nothing is modified)."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "datasets" / "bottle" / "bottle"
LOG_DIR = PROJECT_ROOT / "logs"

EXPECTED_IMAGES = {
    ("train", "good"): 209,
    ("test", "good"): 20,
    ("test", "broken_large"): 20,
    ("test", "broken_small"): 22,
    ("test", "contamination"): 21,
}
EXPECTED_MASKS = {"broken_large": 20, "broken_small": 22, "contamination": 21}
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


def list_images(folder: Path):
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    root = parser.parse_args().root

    problems = []
    report = {"dataset_root": str(root), "image_counts": {}, "mask_counts": {},
              "image_sizes": {}, "mask_checks": {}, "problems": problems}

    # 1. Image counts
    for (split, cls), expected in EXPECTED_IMAGES.items():
        images = list_images(root / split / cls)
        report["image_counts"][f"{split}/{cls}"] = {"found": len(images), "expected": expected}
        if len(images) != expected:
            problems.append(f"{split}/{cls}: found {len(images)}, expected {expected}")

        sizes = set()
        for p in images:
            with Image.open(p) as im:
                sizes.add(f"{im.size[0]}x{im.size[1]} {im.mode}")
        report["image_sizes"][f"{split}/{cls}"] = sorted(sizes)
        if len(sizes) > 1:
            problems.append(f"{split}/{cls}: mixed image sizes/modes {sorted(sizes)}")

    # 2. Masks: one per defective test image, same size, binary, not empty
    for cls, expected in EXPECTED_MASKS.items():
        masks = list_images(root / "ground_truth" / cls)
        report["mask_counts"][cls] = {"found": len(masks), "expected": expected}
        if len(masks) != expected:
            problems.append(f"ground_truth/{cls}: found {len(masks)}, expected {expected}")

        ok = 0
        for img_path in list_images(root / "test" / cls):
            mask_path = root / "ground_truth" / cls / f"{img_path.stem}_mask.png"
            if not mask_path.is_file():
                problems.append(f"missing mask for test/{cls}/{img_path.name}")
                continue
            with Image.open(img_path) as im, Image.open(mask_path) as mk:
                if im.size != mk.size:
                    problems.append(f"size mismatch: {img_path.name} {im.size} vs mask {mk.size}")
                    continue
                values = set(np.unique(np.array(mk)).tolist())
            if not values.issubset({0, 255}):
                problems.append(f"{mask_path.name}: non-binary values {sorted(values)[:6]}")
                continue
            if 255 not in values:
                problems.append(f"{mask_path.name}: mask is empty")
                continue
            ok += 1
        report["mask_checks"][cls] = {"valid_image_mask_pairs": ok}

    # Report
    LOG_DIR.mkdir(exist_ok=True)
    out = LOG_DIR / "dataset_validation.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps({k: v for k, v in report.items() if k != "problems"}, indent=2))
    if problems:
        print("\nFAIL - problems found:")
        for p in problems:
            print(" -", p)
        raise SystemExit(1)
    print("\nPASS - dataset matches the expected structure.")
    print(f"Report saved to: {out}")


if __name__ == "__main__":
    main()