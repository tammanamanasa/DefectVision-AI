"""Visual Defect Detection for Manufacturing Quality Control - Streamlit app.

Every number and image shown comes from the real trained PatchCore model and the
real result files produced by train.py / test.py / evaluation.py. Nothing is hardcoded.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import utils  # clears CUDA_VISIBLE_DEVICES=-1 for this process; must come before torch is imported
from utils import device_info, load_config, resolve

import json

import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Visual Defect Detection", page_icon="🔍", layout="wide")

cfg = load_config()
OUT = resolve(cfg["paths"]["outputs"])
LOGS = resolve(cfg["paths"]["logs"])
DATA = resolve(cfg["dataset"]["root"]) / cfg["dataset"]["category"]
EVAL = OUT / "evaluation"

st.markdown(
    """
<style>
.block-container {padding-top: 1.4rem;}
.banner {background: linear-gradient(90deg,#2a6fb0,#7db3e0); color: white;
         padding: 18px 24px; border-radius: 10px; margin-bottom: 18px;}
.banner h1 {color: white; font-size: 1.7rem; margin: 0;}
.banner p {margin: 4px 0 0 0; opacity: 0.92;}
.result-normal {background:#e8f5e9; border-left:8px solid #2e7d32; padding:14px 18px;
                border-radius:8px; font-size:1.3rem; color:#1b5e20; margin-bottom:12px;}
.result-defect {background:#fdecea; border-left:8px solid #c62828; padding:14px 18px;
                border-radius:8px; font-size:1.3rem; color:#8e0000; margin-bottom:12px;}
</style>
""",
    unsafe_allow_html=True,
)


def banner(subtitle):
    st.markdown(
        f"<div class='banner'><h1>{cfg['project']['title']}</h1><p>{subtitle}</p></div>",
        unsafe_allow_html=True,
    )


@st.cache_data
def read_json(path):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data
def read_csv(path):
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def count_images():
    rows = []
    for split in ["train", "test", "ground_truth"]:
        base = DATA / split
        if base.is_dir():
            for d in sorted(base.iterdir()):
                if d.is_dir():
                    rows.append({"Split": split, "Class": d.name, "Images": len(list(d.glob("*.png")))})
    return pd.DataFrame(rows)


@st.cache_resource
def get_device():
    return device_info()


@st.cache_resource(show_spinner="Loading the trained PatchCore model...")
def get_detector():
    from inference import DefectDetector
    return DefectDetector(cfg)


def missing(what):
    st.warning(f"{what} not found yet. Run the matching script first (see README / the build steps).")


# ------------------------------------------------------------------ A. Dashboard
def page_dashboard():
    banner(f"Team {cfg['project']['team']}  |  Use Case {cfg['project']['use_case']}  |  PatchCore on MVTec AD (bottle)")

    st.subheader("Project overview")
    st.write(
        "This system inspects bottles for manufacturing defects. It learns what a **normal** bottle looks like "
        "from defect-free images only (PatchCore: a memory bank of normal patch features from a pretrained "
        "WideResNet-50-2). A new image is compared patch by patch with that memory bank, giving an image-level "
        "anomaly score, a pixel-level heatmap, and a predicted defect outline."
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Dataset")
        st.write("**MVTec AD**, category **bottle** (real images and real ground-truth masks).")
        counts = count_images()
        if counts.empty:
            missing("Dataset")
        else:
            st.dataframe(counts, hide_index=True)
    with right:
        st.subheader("Model")
        m, t = cfg["model"], read_json(LOGS / "training_log.json")
        dev = get_device()
        rows = {
            "Algorithm": "PatchCore (Anomalib)",
            "Backbone": f"{m['backbone']} (ImageNet pretrained)",
            "Feature layers": ", ".join(m["layers"]),
            "Coreset sampling ratio": m["coreset_sampling_ratio"],
            "Nearest neighbours": m["num_neighbors"],
            "Preprocessing": f"resize {cfg['preprocessing']['resize']} then center crop {cfg['preprocessing']['center_crop']}",
            "Device": dev["name"] if dev["device"] == "cuda" else "CPU",
        }
        if t:
            rows["Memory bank (rows x features)"] = " x ".join(str(v) for v in t["memory_bank_shape"])
            rows["Training time"] = f"{t['training_seconds']} s on {t['trained_on']}"
        st.dataframe(pd.DataFrame({"Setting": list(rows), "Value": [str(v) for v in rows.values()]}), hide_index=True)

    st.subheader("Evaluation metrics (our own experiment)")
    metrics = read_json(EVAL / "metrics.json")
    if not metrics:
        missing("Evaluation metrics")
        return
    im, px = metrics["image_level"], metrics["pixel_level"]
    c = st.columns(4)
    c[0].metric("Image AUROC", f"{im['image_auroc']:.4f}")
    c[1].metric("Image F1", f"{im['image_f1']:.4f}")
    c[2].metric("Pixel AUROC", f"{px['pixel_auroc']:.4f}")
    c[3].metric("Pixel F1", f"{px['pixel_f1']:.4f}")
    st.caption(
        "Thresholded metrics (F1, precision, recall) use a decision threshold tuned on the same test images, "
        "so they can be somewhat optimistic. AUROC does not depend on a threshold. Test set: 83 images."
    )


# ------------------------------------------------------------------ B. Defect Detection
def page_detect():
    banner("Upload a bottle image and run the real PatchCore model")
    st.info(
        "The model was trained only on MVTec AD bottle images (a top-down view into the bottle opening). "
        "Photos taken from a different angle or of other objects are outside what it has learned and are "
        "likely to be flagged as defective."
    )

    source = st.radio("Image source", ["Upload an image", "Pick a test image from MVTec AD"], horizontal=True)
    image_path, gt = None, None

    if source == "Upload an image":
        f = st.file_uploader("Bottle image (PNG or JPG)", type=["png", "jpg", "jpeg"])
        if f is not None:
            up_dir = OUT / "uploads"
            up_dir.mkdir(exist_ok=True)
            image_path = up_dir / "current_upload.png"  # one working file, overwritten each time
            Image.open(f).convert("RGB").save(image_path)
    else:
        results = read_csv(OUT / "test_results.csv")
        if results is None:
            missing("Test results")
            return
        name = st.selectbox("Test image", results["image_name"])
        image_path = DATA / "test" / name
        cls, fname = name.split("/")
        mask_path = DATA / "ground_truth" / cls / f"{Path(fname).stem}_mask.png"
        if mask_path.exists():
            from preprocessing import preprocess_mask
            gt = preprocess_mask(Image.open(mask_path), cfg)

    if image_path is None:
        return
    if not st.button("Run detection", type="primary"):
        return

    with st.spinner("Running PatchCore inference..."):
        r = get_detector().predict_path(image_path)

    if r["is_defective"]:
        st.markdown("<div class='result-defect'>DEFECTIVE - anomaly detected</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='result-normal'>NORMAL - no defect detected</div>", unsafe_allow_html=True)

    c = st.columns(4)
    c[0].metric("Anomaly score", f"{r['score']:.4f}")
    c[1].metric("Decision threshold", "about 0.5 (normalised)")
    c[2].metric("Predicted defect area", f"{100 * r['pred_mask'].mean():.1f}% of image")
    c[3].metric("Time for this call", f"{r['seconds']:.2f} s")

    n = 4 if gt is not None else 3
    cols = st.columns(n)
    cols[0].image(r["image"], caption="Input (resize 256, center crop 224)", width=320)
    cols[1].image(r["heatmap"], caption="Anomaly heatmap", width=320)
    cols[2].image(r["boundary"], caption="Predicted defect boundary", width=320)
    if gt is not None:
        cols[3].image(gt * 255, caption="Ground-truth mask", width=320)
    st.caption("Heatmap colours use the same scale as the test-set figures (red = most anomalous).")


# ------------------------------------------------------------------ C. Visual Analysis
def page_visual():
    banner("Four-panel comparison: input, ground truth, heatmap, predicted boundary")
    df = read_csv(OUT / "test_results.csv")
    if df is None:
        missing("Test results")
        return

    c1, c2 = st.columns([2, 1])
    classes = c1.multiselect("Defect type", sorted(df["defect_type"].unique()), default=sorted(df["defect_type"].unique()))
    only_wrong = c2.checkbox("Only wrong predictions")
    view = df[df["defect_type"].isin(classes)]
    if only_wrong:
        view = view[~view["correct"]]
    if view.empty:
        st.info("No images match these filters.")
        return

    name = st.selectbox("Test image", view["image_name"])
    row = view[view["image_name"] == name].iloc[0]
    cls, fname = name.split("/")
    panel = OUT / "four_panel" / cls / f"{Path(fname).stem}_panel.png"
    if panel.exists():
        st.image(str(panel), width=1100)
    else:
        missing("Four-panel figure (run src/generate_outputs.py)")

    st.dataframe(pd.DataFrame([{
        "Image": row["image_name"], "Actual": row["actual_label"], "Predicted": row["predicted_label"],
        "Anomaly score": round(row["anomaly_score"], 4),
        "True defect pixels": row["gt_defect_pixels"], "Predicted defect pixels": row["pred_defect_pixels"],
    }]), hide_index=True)
    st.caption("Predicted outlines are smooth and usually a little larger than the true defect, because "
               "PatchCore builds its map from a coarse feature grid.")


# ------------------------------------------------------------------ D. Dataset Explorer
def page_dataset():
    banner("MVTec AD - bottle category (real dataset images)")
    counts = count_images()
    if counts.empty:
        missing("Dataset")
        return

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Image counts")
        st.dataframe(counts, hide_index=True)
        st.write(f"**Total images (train + test): {int(counts[counts['Split'] != 'ground_truth']['Images'].sum())}**")
    with right:
        st.subheader("Images per class")
        chart = counts[counts["Split"] != "ground_truth"].copy()
        chart["Group"] = chart["Split"] + " / " + chart["Class"]
        st.bar_chart(chart.set_index("Group")["Images"])

    st.subheader("Sample images")
    avail = counts[counts["Split"] != "ground_truth"]
    c1, c2, c3 = st.columns(3)
    split = c1.selectbox("Split", sorted(avail["Split"].unique()))
    cls = c2.selectbox("Class", avail[avail["Split"] == split]["Class"].tolist())
    n = c3.slider("How many", 2, 6, 4)
    show_masks = st.checkbox("Show ground-truth masks (defective test classes)", value=False)

    files = sorted((DATA / split / cls).glob("*.png"))[:n]
    cols = st.columns(n)
    for col, p in zip(cols, files):
        col.image(str(p), caption=f"{split}/{cls}/{p.name}", width=250)
        if show_masks and split == "test" and cls != "good":
            mp = DATA / "ground_truth" / cls / f"{p.stem}_mask.png"
            if mp.exists():
                col.image(str(mp), caption="ground-truth mask", width=250)


# ------------------------------------------------------------------ E. Evaluation
def page_evaluation():
    banner("Evaluation of our trained model on the 83 MVTec AD bottle test images")
    metrics = read_json(EVAL / "metrics.json")
    if not metrics:
        missing("Evaluation results")
        return
    im, px, bench = metrics["image_level"], metrics["pixel_level"], metrics.get("benchmark")

    st.subheader("Image-level metrics")
    c = st.columns(5)
    c[0].metric("AUROC", f"{im['image_auroc']:.4f}")
    c[1].metric("F1", f"{im['image_f1']:.4f}")
    c[2].metric("Precision", f"{im['image_precision']:.4f}")
    c[3].metric("Recall", f"{im['image_recall']:.4f}")
    c[4].metric("Accuracy", f"{im['image_accuracy']:.4f}")

    st.subheader("Pixel-level metrics")
    c = st.columns(5)
    c[0].metric("AUROC", f"{px['pixel_auroc']:.4f}")
    c[1].metric("Precision", f"{px['pixel_precision']:.4f}")
    c[2].metric("Recall", f"{px['pixel_recall']:.4f}")
    c[3].metric("F1", f"{px['pixel_f1']:.4f}")
    c[4].metric("IoU", f"{px['pixel_iou']:.4f}")

    if bench:
        st.subheader("Inference time")
        st.write(f"**{bench['median_ms_per_image']} ms per image** (median; mean {bench['mean_ms_per_image']} ms) "
                 f"on {bench['device']}, batch size {bench['batch_size']}. Model step only - it excludes reading "
                 f"the image file and loading the checkpoint, so one-off calls in the app take longer.")

    st.subheader("Charts")
    c1, c2, c3 = st.columns(3)
    for col, name, cap in [(c1, "confusion_matrix.png", "Confusion matrix"),
                           (c2, "roc_curve.png", "ROC curve (image level)"),
                           (c3, "score_distribution.png", "Score distribution")]:
        if (EVAL / name).exists():
            col.image(str(EVAL / name), caption=cap, width=420)

    per_class = read_csv(EVAL / "per_class_summary.csv")
    if per_class is not None:
        st.subheader("Per-class results")
        st.dataframe(per_class, hide_index=True)
        st.bar_chart(per_class.set_index("defect_type")["image_accuracy"])

    results = read_csv(OUT / "test_results.csv")
    if results is not None:
        st.subheader("Test results (all 83 images)")
        only_wrong = st.checkbox("Show only wrong predictions", key="eval_wrong")
        shown = results[~results["correct"]] if only_wrong else results
        st.dataframe(shown, hide_index=True)
        st.download_button("Download test_results.csv", results.to_csv(index=False), "test_results.csv", "text/csv")

    with st.expander("Important notes about these results"):
        st.write(
            "- The decision threshold was tuned on the same test images (Anomalib default), so F1, precision, "
            "recall and accuracy can be somewhat optimistic. AUROC is threshold-free.\n"
            "- Pixel metrics pool all 83 test images, including normal ones.\n"
            "- Only 83 test images (20 normal): one image changes the percentages noticeably."
        )
    with st.expander("Published benchmark (reference only - not our experiment)"):
        st.write(
            "Roth et al., *Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022 (arXiv:2106.08265). "
            "Average over all 15 MVTec AD categories with a WideResNet-50 backbone and 10% coreset: image AUROC "
            "98.9%, pixel AUROC 98.1% (paper's backbone ablation table). These are averages over all categories "
            "and are not directly comparable to our bottle-only results. Please verify exact figures in the paper."
        )


PAGES = {
    "Dashboard": page_dashboard,
    "Defect Detection": page_detect,
    "Visual Analysis": page_visual,
    "Dataset Explorer": page_dataset,
    "Evaluation": page_evaluation,
}
st.sidebar.title("Inspection Console")
choice = st.sidebar.radio("Navigation", list(PAGES))
st.sidebar.caption(f"Team {cfg['project']['team']} | Use Case {cfg['project']['use_case']}")
PAGES[choice]()