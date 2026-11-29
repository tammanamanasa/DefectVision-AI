"""Preprocessing: resize 256 -> center crop 224 -> ImageNet normalisation."""
import numpy as np
import torch
from anomalib.models import Patchcore
from PIL import Image
from torchvision.transforms import v2


def build_pre_processor(cfg):
    """The pre-processor handed to PatchCore, so training and testing use
    exactly the pipeline from the brief."""
    size = cfg["preprocessing"]["resize"]
    crop = cfg["preprocessing"]["center_crop"]
    return Patchcore.configure_pre_processor(
        image_size=(size, size), center_crop_size=(crop, crop)
    )


def preprocess_image(pil_image, cfg):
    """RGB PIL image -> normalised tensor [3, 224, 224] (used for checks)."""
    size = cfg["preprocessing"]["resize"]
    crop = cfg["preprocessing"]["center_crop"]
    pipeline = v2.Compose([
        v2.Resize((size, size), antialias=True),
        v2.CenterCrop((crop, crop)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=cfg["preprocessing"]["mean"], std=cfg["preprocessing"]["std"]),
    ])
    return pipeline(pil_image.convert("RGB"))


def preprocess_mask(pil_mask, cfg):
    """Mask -> binary array [224, 224]. NEAREST keeps labels strictly 0/1."""
    size = cfg["preprocessing"]["resize"]
    crop = cfg["preprocessing"]["center_crop"]
    m = pil_mask.convert("L").resize((size, size), Image.NEAREST)
    left = (size - crop) // 2
    m = m.crop((left, left, left + crop, left + crop))
    return (np.array(m) > 127).astype(np.uint8)