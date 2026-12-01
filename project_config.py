"""Load repository configuration and resolve project-relative paths."""

import os
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"
DATASET_ROOT_ENV = "CACLMAMBA_DATASET_ROOT"


def load_config():
    with CONFIG_PATH.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {CONFIG_PATH}")
    config["dataset_root"] = os.environ.get(
        DATASET_ROOT_ENV, config["dataset_root"]
    )
    return config


def project_path(value):
    """Resolve relative paths from the repository root, independent of cwd."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path
