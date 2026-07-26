"""Report-conditioned lesion localization with a fine-tuned VoxTell backbone."""

from report_voxtell.localization.adapter import (
    ChannelAdapter,
    ReportLocalizer,
    resize_positional_embedding,
    unfreeze_text_conditioning,
)
from report_voxtell.localization.export import (
    export_similarity_maps,
    load_localizer,
    load_similarity_map,
)
from report_voxtell.localization.finetune import LocalizerConfig, finetune, split_case_hashes
from report_voxtell.localization.losses import LocalizationLossWeights, localization_loss
from report_voxtell.localization.support import prostate_support, reported_zone_masks

__all__ = [
    "ChannelAdapter",
    "LocalizationLossWeights",
    "LocalizerConfig",
    "ReportLocalizer",
    "export_similarity_maps",
    "finetune",
    "load_localizer",
    "load_similarity_map",
    "localization_loss",
    "prostate_support",
    "reported_zone_masks",
    "resize_positional_embedding",
    "split_case_hashes",
    "unfreeze_text_conditioning",
]
