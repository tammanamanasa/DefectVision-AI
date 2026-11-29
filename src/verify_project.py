"""Phase 8: read-only verification of the whole project."""
import utils  # clears CUDA_VISIBLE_DEVICES=-1 for this process; must come first

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))


# 1. environment
check("Using the project's own .venv", Path(sys.prefix).resolve() == (ROOT / ".venv").resolve(), sys.prefix)
import torch
check("PyTorch sees the GPU", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")

# 2. required files
required = ["config.yaml", "app.py", "requirements.txt", "README.md", ".gitignore",
            "models/patchcore_bottle.ckpt", "outputs/test_results.csv", "outputs/raw_predictions.npz",
            "outputs/evaluation/metrics.json", "outputs/evaluation/evaluation_report.md",
            "outputs/evaluation/confusion_matrix.png", "logs/training_log.json",
            "logs/dataset_validation.json", "logs/benchmark.json"]
for rel in required:
    check(f"File exists: {rel}", (ROOT / rel).is_file())

# 3. dataset validation report
vp = ROOT / "logs/dataset_validation.json"
if vp.exists():
    check("Dataset validation report has no problems", json.loads(vp.read_text())["problems"] == [])

# 4. results are consistent
csv_p, met_p = ROOT / "outputs/test_results.csv", ROOT / "outputs/evaluation/metrics.json"
if csv_p.exists() and met_p.exists():
    df = pd.read_csv(csv_p)
    m = json.loads(met_p.read_text())["image_level"]
    check("Test CSV has 83 images", len(df) == 83, str(len(df)))
    a, p = df["actual_label"] == "defective", df["predicted_label"] == "defective"
    cm = {"true_positive": int((a & p).sum()), "true_negative": int((~a & ~p).sum()),
          "false_positive": int((~a & p).sum()), "false_negative": int((a & ~p).sum())}
    check("Confusion matrix in metrics.json matches the CSV",
          all(m[k] == v for k, v in cm.items()), str(cm))

# 5. generated figures
for folder, label in [("outputs/four_panel", "four-panel figures"), ("heatmaps", "heatmaps"),
                      ("outputs/boundaries", "boundary images")]:
    n = len(list((ROOT / folder).rglob("*.png"))) if (ROOT / folder).exists() else 0
    check(f"83 {label}", n == 83, f"found {n}")

# 6. isolation: nothing may point at the older project folder
bad = []
for f in list((ROOT / "src").glob("*.py")) + [ROOT / "app.py", ROOT / "config.yaml"]:
    if f.name != "verify_project.py" and f.exists():
        if re.search(r"Visual-Defect-Detection(?!-Final)", f.read_text(encoding="utf-8", errors="ignore")):
            bad.append(f.name)
check("No file refers to the old project folder", not bad, ", ".join(bad))

width = max(len(n) for n, _, _ in results)
for name, ok, detail in results:
    print(f"[{'PASS' if ok else 'FAIL'}] {name:<{width}}  {detail}")
failed = [n for n, ok, _ in results if not ok]
print(f"\n{len(results) - len(failed)} of {len(results)} checks passed.")
sys.exit(1 if failed else 0)