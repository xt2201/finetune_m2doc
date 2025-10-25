"""OCR engines and text extraction."""

from .base import BaseOCREngine
from .easyocr_engine import EasyOCREngine
from .factory import (
    OCRFactory,
    extract_text_bboxes_with_reader,
    init_easyocr_from_config,
)

__all__ = [
    "BaseOCREngine",
    "EasyOCREngine",
    "OCRFactory",
    "extract_text_bboxes_with_reader",
    "init_easyocr_from_config",
]
