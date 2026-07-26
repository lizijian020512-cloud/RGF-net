"""Target-generation utilities for lesion localization."""

from .perturb import (
    ComponentPerturbation,
    MultiplicityError,
    PerturbationConfig,
    PerturbationProvenance,
    perturb_lesions,
)

__all__ = [
    "ComponentPerturbation",
    "MultiplicityError",
    "PerturbationConfig",
    "PerturbationProvenance",
    "perturb_lesions",
]
