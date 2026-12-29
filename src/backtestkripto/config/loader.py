"""Configuration file loading and validation utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from backtestkripto.config.schema import AppConfig
from backtestkripto.core.exceptions import ConfigurationError


def load_config(path: str | Path) -> AppConfig:
    """Load and validate a YAML or JSON configuration file into an AppConfig."""
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigurationError(f"Configuration file not found: {config_path}")

    try:
        raw_text = config_path.read_text(encoding="utf-8")
        if config_path.suffix.lower() in {".yaml", ".yml"}:
            data = yaml.safe_load(raw_text)
        elif config_path.suffix.lower() == ".json":
            data = json.loads(raw_text)
        else:
            raise ConfigurationError(
                f"Unsupported config file extension '{config_path.suffix}'. Use .yaml, .yml, or .json."
            )
    except ConfigurationError:
        raise
    except Exception as exc:
        raise ConfigurationError(f"Failed to parse configuration file {config_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigurationError(f"Configuration root must be a mapping in {config_path}")

    return parse_config_dict(data)


def parse_config_dict(data: dict[str, Any]) -> AppConfig:
    """Validate a raw dictionary into an AppConfig."""
    try:
        return AppConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigurationError(f"Configuration validation failed:\n{exc}") from exc
