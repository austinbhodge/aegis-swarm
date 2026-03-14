"""YAML configuration loader with defaults merging."""

from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override into base. Override values take precedence."""
    merged = base.copy()
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(
    config_path: str | Path,
    defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load a YAML config file and merge with optional defaults.

    Args:
        config_path: Path to the YAML configuration file.
        defaults: Default values. Config file values override these.

    Returns:
        Merged configuration dictionary.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        if defaults is not None:
            return defaults.copy()
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        file_config = yaml.safe_load(f) or {}

    if defaults is not None:
        return _deep_merge(defaults, file_config)
    return file_config
