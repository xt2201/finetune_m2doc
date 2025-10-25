"""Argument parser utilities for command-line interfaces."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import yaml


def load_project_config(path: Path) -> Dict[str, Any]:
    """Load project configuration from YAML file.
    
    Args:
        path: Path to YAML configuration file
        
    Returns:
        Configuration dictionary
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        ValueError: If config file is not a valid mapping
    """
    if not path.exists():
        raise FileNotFoundError(f"Config file not found at {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError("config.yml must contain a mapping at the root level")
    return data


def bootstrap_config_parser() -> Tuple[argparse.Namespace, Iterable[str]]:
    """Create a minimal parser to extract config file path.
    
    This allows loading config before building the full parser with
    config-dependent options.
    
    Returns:
        Tuple of (parsed args, remaining unparsed args)
    """
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument(
        "--config-yaml",
        default="config.yml",
        help="Path to the YAML configuration file (default: config.yml)",
    )
    return bootstrap.parse_known_args()


def build_inference_parser(
    *,
    defaults: Dict[str, Any],
    model_choices: Iterable[str],
) -> argparse.ArgumentParser:
    """Build argument parser for inference command-line interface.
    
    Args:
        defaults: Default values from configuration
        model_choices: Available model identifiers
        
    Returns:
        Configured argument parser
    """
    parser = argparse.ArgumentParser(
        description="Run M2Doc document layout inference",
        add_help=True,
    )
    parser.add_argument(
        "--config-yaml",
        default=defaults.get("config_yaml", "config.yml"),
        help="Path to the YAML configuration file",
    )
    choices = sorted(model_choices)
    model_kwargs: Dict[str, Any] = {
        "default": defaults.get("model", "dino_r50"),
        "help": "Model identifier declared in config.yml",
    }
    if choices:
        model_kwargs["choices"] = choices
    parser.add_argument("--model", **model_kwargs)
    parser.add_argument(
        "--threshold",
        type=float,
        default=float(defaults.get("threshold", 0.3)),
        help="Confidence threshold for visualisation",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU inference even if CUDA is available",
    )
    parser.add_argument(
        "--quick-test",
        action="store_true",
        help="Run the built-in demo on the sample document",
    )
    return parser
