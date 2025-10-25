"""Custom training hooks for MMDetection.

This module re-exports all custom hooks from the hooks/ subpackage for easy imports.
All hooks have been modularized into separate files for better maintainability.

Available hooks:
- WandbPredictionHook: Log prediction visualizations to Weights & Biases
- HuggingFaceCheckpointHook: Upload checkpoints to HuggingFace Hub with metric tracking
- StepValidationHook: Run validation every N iterations instead of every epoch
- WandbMetricsTableHook: Log detailed per-class metrics tables to W&B
- RichProgressBarHook: Professional progress bar with rich formatting

Usage:
    from src.training.hook import WandbPredictionHook
    from src.training.hook import HuggingFaceCheckpointHook
    from src.training.hook import RichProgressBarHook
    # etc.
"""
from __future__ import annotations

# Re-export all hooks
from .hooks import (
    HuggingFaceCheckpointHook,
    RichProgressBarHook,
    StepValidationHook,
    WandbMetricsTableHook,
    WandbPredictionHook,
)

__all__ = [
    "HuggingFaceCheckpointHook",
    "RichProgressBarHook",
    "StepValidationHook",
    "WandbMetricsTableHook",
    "WandbPredictionHook",
]
