"""Base OCR engine interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Tuple

import numpy as np


class BaseOCREngine(ABC):
    """Abstract base class for OCR engines."""

    @abstractmethod
    def extract_text_bboxes(self, image_path: Path) -> Tuple[np.ndarray, List[str]]:
        """
        Run OCR on an image and return bounding boxes and texts.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Tuple of (bboxes, texts) where:
            - bboxes: np.ndarray of shape (N, 4) with [x1, y1, x2, y2]
            - texts: List of N text strings
        """
        pass
