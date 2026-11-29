"""Builds the datamodule and the PatchCore model from config.yaml."""
from anomalib.data import MVTecAD
from anomalib.models import Patchcore

from preprocessing import build_pre_processor
from utils import resolve


def build_datamodule(cfg):
    return MVTecAD(
        root=resolve(cfg["dataset"]["root"]),
        category=cfg["dataset"]["category"],
        train_batch_size=cfg["training"]["train_batch_size"],
        eval_batch_size=cfg["training"]["eval_batch_size"],
        num_workers=cfg["training"]["num_workers"],
    )


def build_model(cfg):
    m = cfg["model"]
    return Patchcore(
        backbone=m["backbone"],
        layers=m["layers"],
        pre_trained=m["pre_trained"],
        coreset_sampling_ratio=m["coreset_sampling_ratio"],
        num_neighbors=m["num_neighbors"],
        pre_processor=build_pre_processor(cfg),
    )