"""Training hooks package for MMDetection integration.

This package contains custom hooks for:
- WandB prediction visualization
- HuggingFace checkpoint upload with metric tracking
- Step-based validation
- WandB metrics table logging
- Rich progress bar display
"""
from __future__ import annotations

from .huggingface_checkpoint import HuggingFaceCheckpointHook
from .progress_bar import RichProgressBarHook
from .step_validation import StepValidationHook
from .wandb_metrics import WandbMetricsTableHook
from .wandb_prediction import WandbPredictionHook

__all__ = [
    "HuggingFaceCheckpointHook",
    "RichProgressBarHook",
    "StepValidationHook",
    "WandbMetricsTableHook",
    "WandbPredictionHook",
]
