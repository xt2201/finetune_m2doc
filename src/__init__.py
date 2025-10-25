"""Core modules for the M2Doc inference runner."""

# Backward compatibility - re-export from new structure
from .core import ProjectPaths, run_command
from .models import download_model, load_mmdet_model
from .ocr import (
    BaseOCREngine,
    EasyOCREngine,
    OCRFactory,
    extract_text_bboxes_with_reader,
    init_easyocr_from_config,
)
from .ocr_compat import extract_text_bboxes, extract_text_bboxes_from_config
from .setup import setup_environment
from .visualization import visualize_results
from .inference import run_inference
from .utils import upload_to_huggingface
from .cli import bootstrap_config_parser, build_inference_parser, load_project_config

__all__ = [
    # Core
    "ProjectPaths",
    "run_command",
    # Models
    "download_model",
    "load_mmdet_model",
    # OCR
    "BaseOCREngine",
    "EasyOCREngine",
    "OCRFactory",
    "extract_text_bboxes",
    "extract_text_bboxes_from_config",
    "extract_text_bboxes_with_reader",
    "init_easyocr_from_config",
    # Setup
    "setup_environment",
    # Visualization
    "visualize_results",
    # Inference
    "run_inference",
    # Utils
    "upload_to_huggingface",
    # CLI
    "bootstrap_config_parser",
    "build_inference_parser",
    "load_project_config",
]
