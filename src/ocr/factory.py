"""OCR factory for creating engine instances."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import yaml

from .base import BaseOCREngine
from .easyocr_engine import EasyOCREngine

__all__ = ["OCRFactory", "extract_text_bboxes_with_reader", "init_easyocr_from_config"]


class OCRFactory:
    """Factory methods to build OCR engines based on configuration."""

    @staticmethod
    def create(
        model: str,
        *,
        languages: Optional[Iterable[str]] = None,
        use_gpu: bool = True,
        paragraph: bool = True,
        **kwargs: Any,
    ) -> BaseOCREngine:
        """
        Create an OCR engine instance.
        
        Args:
            model: OCR model type ('easyocr', 'easydocr', etc.)
            languages: Language codes for OCR
            use_gpu: Whether to use GPU acceleration
            paragraph: Whether to use paragraph mode (EasyOCR)
            **kwargs: Additional engine-specific arguments
            
        Returns:
            Configured OCR engine instance
        """
        model = (model or "").lower()
        
        if model in {"easyocr", "easydocr", "easy_ocr"}:
            if languages is None:
                languages = ["en", "vi"]
            return EasyOCREngine.create(
                languages=list(languages),
                use_gpu=use_gpu,
                paragraph=paragraph,
                **kwargs,
            )
        
        raise ValueError(
            f"Unsupported OCR model '{model}'. "
            f"Supported models: easyocr"
        )

    @staticmethod
    def create_from_config(config_path: Path) -> BaseOCREngine:
        """
        Create OCR engine from config.yml file.
        
        Args:
            config_path: Path to config.yml
            
        Returns:
            Configured OCR engine instance
        """
        config = _load_config(config_path)
        ocr_cfg = config.get("ocr", {})
        model_name = ocr_cfg.get("model", "easyocr")
        easy_cfg = ocr_cfg.get("easydocr", {})
        languages = easy_cfg.get("lang")
        use_gpu = bool(easy_cfg.get("gpu", True))
        paragraph = bool(easy_cfg.get("paragraph", True))
        
        return OCRFactory.create(
            model_name,
            languages=languages,
            use_gpu=use_gpu,
            paragraph=paragraph,
            config_path=config_path,
        )


def init_easyocr_from_config(config_path: Path):
    """
    Backward compatible helper returning raw EasyOCR reader from config.
    
    Args:
        config_path: Path to config.yml
        
    Returns:
        EasyOCR Reader instance
    """
    engine = OCRFactory.create_from_config(config_path)
    if isinstance(engine, EasyOCREngine):
        return engine.reader
    raise TypeError(f"Expected EasyOCREngine, got {type(engine)}")


def extract_text_bboxes_with_reader(
    reader,
    image_path: Path,
) -> Tuple[np.ndarray, List[str]]:
    """
    Extract OCR results using a pre-created reader (legacy helper).
    
    Args:
        reader: EasyOCR Reader instance
        image_path: Path to image
        
    Returns:
        Tuple of (bboxes, texts)
    """
    paragraph = getattr(reader, "_paragraph_mode", True)
    engine = EasyOCREngine(reader=reader, paragraph=paragraph)
    return engine.extract_text_bboxes(image_path)


def _load_config(config_path: Path) -> Dict[str, Any]:
    """Load YAML configuration file."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at {config_path}")
    
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    
    if not isinstance(data, dict):
        raise ValueError("Config file must contain a mapping at the top level.")
    
    return data
