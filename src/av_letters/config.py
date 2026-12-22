"""Load the YAML config. All settings live there, not in the code."""

from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    """Read a config file, make its paths absolute and check the talker groups."""
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["paths"] = {name: PROJECT_ROOT / p for name, p in config["paths"].items()}

    everyone = [t for group in config["talkers"].values() for t in group]
    if len(everyone) != len(set(everyone)):
        raise ValueError("A talker appears in more than one group in the config")
    return config
