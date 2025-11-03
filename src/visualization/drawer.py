"""Visualization helpers for detection outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable

import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

# Default label map (DocLayNet 11 classes)
_LABEL_MAP_DOCLAYNET: Dict[int, str] = {
    0: "Caption",
    1: "Footnote",
    2: "Formula",
    3: "List-item",
    4: "Page-footer",
    5: "Page-header",
    6: "Picture",
    7: "Section-header",
    8: "Table",
    9: "Text",
    10: "Title",
}

# Custom label map for finetuned M2Doc model (10 classes)
_LABEL_MAP_M2DOC: Dict[int, str] = {
    0: "Text",
    1: "Title",
    2: "List-item",
    3: "Table",
    4: "Figure",
    5: "Form",
    6: "Footnote",
    7: "Useless",
    8: "Header",
    9: "Footer",
}

# Use M2Doc mapping by default (for finetuned models)
_LABEL_MAP: Dict[int, str] = _LABEL_MAP_M2DOC


def visualize_results(
    image_path: Path,
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    threshold: float,
    output_path: Path,
) -> None:
    """Visualize detection results with bounding boxes and labels."""

    print(f"\nVisualizing results (threshold: {threshold})...")

    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Error: Could not load image from {image_path}")
        return

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(1, figsize=(20, 14))
    ax.imshow(img)

    colors = plt.cm.tab20(np.linspace(0, 1, len(_LABEL_MAP)))
    boxes_filtered, scores_filtered, labels_filtered = _filter_detections(boxes, scores, labels, threshold)
    boxes_filtered, scores_filtered, labels_filtered = _deduplicate_detections(
        boxes_filtered, scores_filtered, labels_filtered
    )

    if len(scores_filtered) == 0:
        print("No detections found!")
    else:
        print(f"Displaying {len(boxes_filtered)} detections above threshold {threshold}")
        order = np.argsort(-scores_filtered)
        for box, score, label in zip(boxes_filtered[order], scores_filtered[order], labels_filtered[order]):
            _draw_single_detection(ax, box, score, label, colors)

    ax.axis("off")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output_path), dpi=200, bbox_inches="tight", pad_inches=0.1)
    print(f"✓ Visualization saved to {output_path}")

    _render_stats_figure(img, boxes_filtered, scores_filtered, labels_filtered, colors, output_path)
    plt.close("all")


def _filter_detections(boxes, scores, labels, threshold):
    boxes = boxes if boxes.size else np.zeros((0, 4))
    scores = scores if scores.size else np.zeros((0,))
    labels = labels if labels.size else np.zeros((0,), dtype=int)

    valid = scores > threshold
    return boxes[valid], scores[valid], labels[valid].astype(int)


def _deduplicate_detections(boxes, scores, labels, *, decimals: int = 2):
    """Keep only the highest scoring label per bounding box.

    Bounding boxes are rounded to ``decimals`` places to stabilise floating point
    noise before grouping. This ensures that duplicated detections that share the
    same spatial coordinates only render once with their highest confidence
    label.
    """

    if len(scores) == 0:
        return boxes, scores, labels

    best_by_box: Dict[tuple, tuple] = {}
    for idx, box in enumerate(boxes):
        key = tuple(np.round(box, decimals=decimals))
        current_score = scores[idx]
        current_label = int(labels[idx])
        stored = best_by_box.get(key)
        if stored is None or current_score > stored[0]:
            best_by_box[key] = (current_score, current_label, idx)

    selected_indices = [value[2] for value in best_by_box.values()]
    selected_indices.sort()

    return boxes[selected_indices], scores[selected_indices], labels[selected_indices]


def _draw_single_detection(ax, box, score, label, colors) -> None:
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    color = colors[int(label) % len(colors)]
    label_name = _LABEL_MAP.get(int(label), f"class_{int(label)}")

    rect = patches.Rectangle((x1, y1), width, height, linewidth=2.5, edgecolor=color, facecolor="none")
    ax.add_patch(rect)
    label_text = f"{label_name}: {score:.2f}"
    ax.text(
        x1,
        y1 - 8,
        label_text,
        bbox=dict(boxstyle="round,pad=0.5", facecolor=color, alpha=0.8),
        fontsize=11,
        color="white",
        weight="bold",
    )


def _render_stats_figure(img, boxes, scores, labels, colors, output_path: Path) -> None:
    stats_output = output_path.with_name(output_path.stem + "_with_stats.png")

    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 12))
    ax1.imshow(img)
    for box, label in zip(boxes, labels):
        x1, y1, x2, y2 = box
        width, height = x2 - x1, y2 - y1
        color = colors[int(label) % len(colors)]
        rect = patches.Rectangle((x1, y1), width, height, linewidth=2, edgecolor=color, facecolor="none")
        ax1.add_patch(rect)
    ax1.axis("off")
    ax1.set_title("Detection Results", fontsize=16, weight="bold")

    if len(labels) > 0:
        unique_labels, counts = np.unique(labels, return_counts=True)
        label_names = [_LABEL_MAP.get(int(label), f"class_{int(label)}") for label in unique_labels]
        label_colors = [colors[int(label) % len(colors)] for label in unique_labels]
        ax2.barh(label_names, counts, color=label_colors)
        ax2.set_xlabel("Count", fontsize=14)
        ax2.set_title("Detection Statistics", fontsize=16, weight="bold")
        ax2.grid(axis="x", alpha=0.3)
        for idx, (name, count) in enumerate(zip(label_names, counts)):
            ax2.text(count, idx, f" {count}", va="center", fontsize=12, weight="bold")
    else:
        ax2.axis("off")
        ax2.set_title("No detections above threshold", fontsize=16, weight="bold")

    plt.tight_layout()
    plt.savefig(str(stats_output), dpi=200, bbox_inches="tight")
    print(f"✓ Visualization with statistics saved to {stats_output}")
