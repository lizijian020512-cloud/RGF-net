"""Versions and shared label conventions for the public pipeline."""

PACKAGE_VERSION = "0.2.0"
PREPROCESSING_VERSION = "paper-1mm-roi96-v1"
REPORT_TEMPLATE_VERSION = "paper-structured-report-v1"
LOCALIZER_VERSION = "paper-voxtell-localizer-v1"
SEGMENTATION_VERSION = "paper-rgfnet-v1"

BACKGROUND_LABEL = 0
PERIPHERAL_ZONE_LABEL = 1
CENTRAL_GLAND_LABEL = 2

CROP_SIZE = (96, 96, 96)
MRI_CHANNELS = 3
