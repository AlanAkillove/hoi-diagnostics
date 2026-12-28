"""HOI-Diagnostics: human-object interaction error diagnosis, coverage and ranking analysis."""

from .version import __version__

from .schema import (
    GroundTruth,
    GTRecord,
    ImageInfo,
    Prediction,
    Predictions,
    SchemaError,
    Taxonomy,
    load_ground_truth,
    load_predictions,
    load_taxonomy,
)
from .diagnose import run_diagnosis
from .budget import run_budget_analysis

__all__ = [
    "__version__",
    "GroundTruth",
    "GTRecord",
    "ImageInfo",
    "Prediction",
    "Predictions",
    "SchemaError",
    "Taxonomy",
    "load_ground_truth",
    "load_predictions",
    "load_taxonomy",
    "run_diagnosis",
    "run_budget_analysis",
]
