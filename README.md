# Visual Defect Detection for Manufacturing Quality Control

Team C2R-28 | Use Case 26 | PatchCore (Anomalib) on MVTec AD, category **bottle**

An end-to-end system that learns what a normal bottle looks like from defect-free images only,
then flags defective bottles with an anomaly score, a heatmap, and a predicted defect outline.
A Streamlit app lets you upload a bottle image and see the result.

## Setup (Windows PowerShell, Python 3.11)

```powershell
Set-Location D:\Visual-Defect-Detection-Final
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

If PowerShell blocks the activation script, run once:
`Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`

## Dataset (manual download)

Download the **bottle** category from https://www.mvtec.com/company/research/datasets/mvtec-ad
(free for non-commercial research; accept the license on the page). Place `bottle.tar.xz` in
`datasets\` and extract it so that the final path is `datasets\bottle\bottle\train`.

```powershell
python src\validate_dataset.py
```

Expected: 209 train images, 83 test images (20 good, 20 broken_large, 22 broken_small, 21 contamination),
and a matching ground-truth mask for every defective test image.

## Run the pipeline

```powershell
python src\train.py          # builds the PatchCore memory bank from the 209 normal images
python src\test.py           # predicts on all 83 test images
python src\generate_outputs.py   # heatmaps, defect boundaries, four-panel figures
python src\benchmark.py      # inference timing
python src\evaluation.py     # metrics, confusion matrix, report
python src\verify_project.py # checks that everything is consistent
streamlit run app.py         # web application
```

`train.py` refuses to replace an existing model unless you add `--overwrite`.
If the GPU runs out of memory (4 GB card), use `python src\train.py --device cpu`.

## Pipeline

Resize 256, center crop 224, ImageNet normalization -> WideResNet-50-2 features (layer2, layer3) ->
memory bank of normal patch features -> greedy coreset sampling (10%) -> nearest-neighbour search
(k = 9) -> anomaly score and pixel-level anomaly map -> normal / defective decision.
Settings are in `config.yaml`.

## Our results (own experiment, 83 test images, bottle only)

See `outputs\evaluation\evaluation_report.md` for the full report. Values from our run on 29 Nov 2026:
image AUROC 1.0000, image F1 0.9920 (82 of 83 correct), pixel AUROC 0.9816,
pixel precision 0.6630, pixel recall 0.8157, about 33 ms per image (model step, RTX 3050, batch 4).

**Caveats:** the decision threshold is tuned on the same test images (Anomalib default), so F1, precision
and recall can be somewhat optimistic; AUROC is threshold-free. The test set is small (20 normal images).
Predicted outlines are smooth and a little larger than the true defects.

## Published benchmark (reference only, not our experiment)

Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022 (arXiv:2106.08265).
Average over all 15 MVTec AD categories, WideResNet-50, 10% coreset: image AUROC 98.9%, pixel AUROC 98.1%
(backbone ablation table). These cover all categories and are not directly comparable to our bottle-only results.

## Troubleshooting

- **GPU not detected although the laptop has one:** an environment variable `CUDA_VISIBLE_DEVICES=-1`
  hides it. The project scripts clear it for their own process automatically. For manual checks, run
  `Remove-Item Env:CUDA_VISIBLE_DEVICES` first.
- **App does not pick up code changes:** file watching is switched off in `.streamlit\config.toml`;
  stop the app with Ctrl+C and start it again.
- **Uploads are flagged defective:** the model only knows MVTec bottle images (top-down view into the opening).

## Project structure

`src\` code (data validation, preprocessing, model setup, training, testing, inference, outputs, evaluation),
`app.py` web app, `config.yaml` settings, `datasets\` data, `models\` trained model,
`outputs\` results, `heatmaps\` heatmaps, `logs\` logs.

---

## 🎥 Project Demo

Watch the complete working demonstration of **DefectVision AI**, showcasing the Streamlit application, image upload, defect detection, anomaly scores, heatmaps, and visual analysis.

**Demo Video:** [Watch DefectVision AI – Live Application Demo]https://drive.google.com/file/d/1JduGiIETqfEImxmiUDA0Wha3TSc23NZR/view?usp=sharing

### Demo Highlights
- Dashboard and model performance metrics
- Uploading bottle images for defect detection
- Identifying normal and defective products
- Anomaly score visualization
- Defect heatmaps and predicted boundaries
- Dataset Explorer and Evaluation results

