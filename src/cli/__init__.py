"""Command-line interface utilities for M2Doc applications."""
from __future__ import annotations

from .parser import bootstrap_config_parser, build_inference_parser, load_project_config

__all__ = [
    "bootstrap_config_parser",
    "build_inference_parser",
    "load_project_config",
]
