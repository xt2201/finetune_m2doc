"""EasyOCR engine implementation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple

import numpy as np

from .base import BaseOCREngine


class EasyOCREngine(BaseOCREngine):
    """EasyOCR-based text extraction engine."""

    def __init__(self, reader: Any, paragraph: bool = True):
        """
        Initialize EasyOCR engine.
        
        Args:
            reader: EasyOCR Reader instance
            paragraph: Whether to use paragraph mode for better text grouping
        """
        self.reader = reader
        self.paragraph = paragraph

    def extract_text_bboxes(self, image_path: Path) -> Tuple[np.ndarray, List[str]]:
        """Run EasyOCR on an image and return bounding boxes and texts."""
        try:
            results = self.reader.readtext(str(image_path), paragraph=self.paragraph)
        except TypeError:
            # Older EasyOCR versions might not accept paragraph kwarg
            results = self.reader.readtext(str(image_path))
        except Exception as exc:  # pylint: disable=broad-except
            print(f"Warning: OCR extraction failed: {exc}")
            return np.zeros((0, 4), dtype=np.float32), []

        text_bboxes: List[List[float]] = []
        texts: List[str] = []

        # Handle both formats: (bbox, text) or (bbox, text, confidence)
        for item in results:
            if len(item) == 3:  # (bbox, text, confidence)
                bbox_points, text, _ = item
            else:  # (bbox, text) - paragraph mode
                bbox_points, text = item
            
            x_coords = [pt[0] for pt in bbox_points]
            y_coords = [pt[1] for pt in bbox_points]
            x1, x2 = min(x_coords), max(x_coords)
            y1, y2 = min(y_coords), max(y_coords)
            text_bboxes.append([x1, y1, x2, y2])
            texts.append(text)

        bbox_array = (
            np.asarray(text_bboxes, dtype=np.float32)
            if text_bboxes
            else np.zeros((0, 4), dtype=np.float32)
        )
        return bbox_array, texts

    @staticmethod
    def create(
        languages: List[str],
        use_gpu: bool = True,
        paragraph: bool = True,
        **kwargs: Any,
    ) -> "EasyOCREngine":
        """
        Create a new EasyOCR engine instance.
        
        Args:
            languages: List of language codes (e.g., ['en', 'vi'])
            use_gpu: Whether to use GPU acceleration
            paragraph: Whether to use paragraph mode
            **kwargs: Additional arguments passed to EasyOCR Reader
            
        Returns:
            Configured EasyOCREngine instance
        """
        try:
            import easyocr  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "EasyOCR is required. Install it with `pip install easyocr`."
            ) from exc

        reader_kwargs = {k: v for k, v in kwargs.items() if k in {"detector", "recognizer"}}

        print(f"Initializing EasyOCR with languages={languages}, gpu={use_gpu}, paragraph={paragraph}")
        reader = easyocr.Reader(languages, gpu=use_gpu, **reader_kwargs)
        setattr(reader, "_paragraph_mode", paragraph)
        
        return EasyOCREngine(reader=reader, paragraph=paragraph)
