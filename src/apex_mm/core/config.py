"""Small explicit YAML configuration loader."""

from pathlib import Path

import yaml


def load_config(path: Path | None) -> dict:
    if path is None:
        return {}
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("configuration must be a YAML mapping")
    return value
