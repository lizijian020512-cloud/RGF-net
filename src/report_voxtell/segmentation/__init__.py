"""Report-guided fusion and csPCa segmentation."""

from report_voxtell.segmentation.dataset import Augmentation, SegmentationDataset
from report_voxtell.segmentation.folds import Fold, fold_seed, make_folds
from report_voxtell.segmentation.inference import predict, save_predictions
from report_voxtell.segmentation.losses import segmentation_loss
from report_voxtell.segmentation.network import RGFNet, build_network, variant_settings
from report_voxtell.segmentation.rgfm import ReportGuidedFusionModule
from report_voxtell.segmentation.training import (
    SegmentationConfig,
    load_model,
    run_epoch,
    train_fold,
)

__all__ = [
    "Augmentation",
    "Fold",
    "RGFNet",
    "ReportGuidedFusionModule",
    "SegmentationConfig",
    "SegmentationDataset",
    "build_network",
    "fold_seed",
    "load_model",
    "make_folds",
    "predict",
    "run_epoch",
    "save_predictions",
    "segmentation_loss",
    "train_fold",
    "variant_settings",
]
