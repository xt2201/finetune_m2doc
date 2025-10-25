"""Optical character recognition helper functions.

This module provides backward-compatible OCR functions for inference.
For preprocessing, use the new OCRFactory pattern in ocr/factory.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple

import numpy as np

from .ocr.factory import OCRFactory


def extract_text_bboxes(
    image_path: Path,
    *,
    languages: Sequence[str] = ("en", "vi"),
    use_gpu: bool = True,
    paragraph: bool = True,
) -> Tuple[np.ndarray, list[str]]:
    """
    Extract text bounding boxes and their recognized strings.
    
    This function provides backward compatibility for inference code.
    Uses EasyOCR by default with paragraph mode for better text grouping.
    
    Args:
        image_path: Path to the image file
        languages: Language codes for OCR (default: English + Vietnamese)
        use_gpu: Whether to use GPU acceleration
        paragraph: Whether to use paragraph mode (recommended)
    
    Returns:
        Tuple of (bboxes, texts) where:
        - bboxes: np.ndarray of shape (N, 4) with [x1, y1, x2, y2]
        - texts: List of N text strings
    """
    print(f"Extracting text bboxes from {image_path}...")

    try:
        # Use OCRFactory to create EasyOCR engine
        ocr_engine = OCRFactory.create(
            "easyocr",
            languages=list(languages),
            use_gpu=use_gpu,
            paragraph=paragraph,
        )
        
        bbox_array, texts = ocr_engine.extract_text_bboxes(image_path)
        print(f"Found {len(bbox_array)} text regions")
        return bbox_array, texts
        
    except ImportError:
        print("Warning: EasyOCR not installed. Install with: pip install easyocr")
        return np.zeros((0, 4), dtype=np.float32), []
    except Exception as exc:
        print(f"Warning: OCR extraction failed: {exc}")
        return np.zeros((0, 4), dtype=np.float32), []


def extract_text_bboxes_from_config(
    image_path: Path, config_path: Path
) -> Tuple[np.ndarray, list[str]]:
    """
    Extract text bboxes using OCR engine configured in config.yml.
    
    Args:
        image_path: Path to the image file
        config_path: Path to config.yml
    
    Returns:
        Tuple of (bboxes, texts)
    """
    print(f"Extracting text bboxes from {image_path} using config...")
    
    try:
        ocr_engine = OCRFactory.create_from_config(config_path)
        bbox_array, texts = ocr_engine.extract_text_bboxes(image_path)
        print(f"Found {len(bbox_array)} text regions")
        return bbox_array, texts
    except Exception as exc:
        print(f"Warning: OCR extraction failed: {exc}")
        return np.zeros((0, 4), dtype=np.float32), []
