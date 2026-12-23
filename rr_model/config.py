"""Paths and settings. Override the paths with environment variables."""

import os

# Built by the auto_abs_lease pipeline
MASTER_DATASET_PATH = os.environ.get(
    "MASTER_DATASET_PATH",
    os.path.expanduser("~/lease-abs-data/processed/master_dataset.parquet"),
)
# Shipped with the package
MODEL_PATH = os.environ.get("RR_MODEL_PATH", os.path.join(os.path.dirname(__file__), "model.pkl"))

BEHAVIOR_REVERSION = 0.95    # monthly persistence of the behavior index gap to its average
MONTHS_PAST_MATURITY = 6     # forecasts run to this long after maturity
RANDOM_STATE = 42
