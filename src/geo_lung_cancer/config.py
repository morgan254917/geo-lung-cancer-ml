"""Configuration handling."""

import logging
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


@dataclass
class Config:
    gse_id: str = "GSE10072"
    random_state: int = 42
    test_size: float = 0.25
    n_splits: int = 5
    n_repeats: int = 5
    k_features: int = 500
    n_bootstrap: int = 1000
    n_jobs: int = -1
    models: tuple = (
        "logistic_l2",
        "logistic_l1",
        "random_forest",
        "gradient_boosting",
    )
    output_dir: str = "outputs"
    raw_dir: str = "data/raw"

    @classmethod
    def from_yaml(cls, path):
        path = Path(path)
        if not path.exists():
            logger.warning("Config %s not found; using defaults.", path)
            return cls()
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid}
        if "models" in filtered:
            filtered["models"] = tuple(filtered["models"])
        return cls(**filtered)
