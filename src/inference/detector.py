"""Inference helpers wrapping the MMDetection API."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Tuple

import numpy as np

from ..ocr_compat import extract_text_bboxes


def run_inference(
    model,
    image_path: Path,
    *,
    device: str = "cuda",
    ocr_callable: Callable[[Path], Tuple[np.ndarray, list[str]]] = extract_text_bboxes,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference with OCR-enhanced inputs."""

    print(f"\nRunning inference on {image_path}...")

    try:
        from mmcv.transforms import Compose, LoadImageFromFile
        import cv2
        import torch
        from mmdet.datasets.transforms import (
            LoadAnnotationsMM,
            PackDetInputsMM,
            ResizeMM,
        )

        text_bboxes, texts = ocr_callable(image_path)

        img = cv2.imread(str(image_path))
        if img is None:
            print(f"Error: Could not load image from {image_path}")
            return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,))

        anno_path = Path(str(image_path).rsplit(".", 1)[0] + ".json")
        anno_data = {"text_bboxes": text_bboxes.tolist(), "texts": texts}
        with anno_path.open("w", encoding="utf-8") as fh:
            json.dump(anno_data, fh)

        print(f"Saved OCR annotations to: {anno_path}")

        pipeline_cfg = model.cfg.test_dataloader.dataset.pipeline
        data_dict = {
            "img_path": str(image_path),
            "img_id": 0,
            "text_bboxes": text_bboxes,
            "texts": texts,
        }

        pipeline_steps = []
        for transform_cfg in pipeline_cfg:
            transform_type = transform_cfg["type"]

            if transform_type == "LoadImageFromFile":
                pipeline_steps.append(LoadImageFromFile())
            elif transform_type == "LoadAnnotationsMM":
                pipeline_steps.append(LoadAnnotationsMM(with_text=True))
            elif transform_type == "ResizeMM":
                args = {k: v for k, v in transform_cfg.items() if k != "type"}
                pipeline_steps.append(ResizeMM(**args))
            elif transform_type == "PackDetInputsMM":
                meta_keys = transform_cfg.get(
                    "meta_keys",
                    ("img_id", "img_path", "ori_shape", "img_shape", "scale_factor", "text_bboxes"),
                )
                pipeline_steps.append(PackDetInputsMM(meta_keys=meta_keys))

        pipeline = Compose(pipeline_steps)
        data = pipeline(data_dict)

        data["inputs"] = [data["inputs"]]
        data["data_samples"] = [data["data_samples"]]

        with torch.no_grad():
            results = model.test_step(data)[0]

        try:
            os.remove(anno_path)
        except OSError:
            pass

        if hasattr(results, "pred_instances"):
            pred = results.pred_instances
            boxes = pred.bboxes.cpu().numpy()
            scores = pred.scores.cpu().numpy()
            labels = pred.labels.cpu().numpy()
            print(f"Found {len(boxes)} detections")
            return boxes, scores, labels

        boxes_list = []
        scores_list = []
        labels_list = []
        for label_id, detections in enumerate(results):
            if len(detections) == 0:
                continue
            for det in detections:
                if len(det) == 5:
                    boxes_list.append(det[:4])
                    scores_list.append(det[4])
                    labels_list.append(label_id)

        if boxes_list:
            boxes = np.asarray(boxes_list)
            scores = np.asarray(scores_list)
            labels = np.asarray(labels_list)
        else:
            boxes = np.zeros((0, 4))
            scores = np.zeros((0,))
            labels = np.zeros((0,))

        print(f"Found {len(boxes)} detections")
        return boxes, scores, labels

    except Exception as exc:  # pragma: no cover - runtime diagnostics
        print(f"Error during inference: {exc}")
        import traceback

        traceback.print_exc()
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,))
