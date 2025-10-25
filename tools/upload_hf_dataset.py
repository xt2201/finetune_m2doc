#!/usr/bin/env python3
"""Upload the local COCO dataset to the Hugging Face Hub.

The script converts the on-disk dataset layout used by M2Doc into a
streamable DatasetDict and optionally pushes it to `xt2201/fci_doclayout`
or any other repository.

Usage:
    python tools/upload_hf_dataset.py --repo-id xt2201/fci_doclayout --push
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

from datasets import Dataset, DatasetDict, Features, Image, Value
from tqdm import tqdm

DEFAULT_CLASSES = [
    "text",
    "title",
    "list-item",
    "table",
    "figure",
    "form",
    "footnote",
    "useless",
    "header",
    "footer",
]


def _load_coco_annotations(annotations_path: Path) -> Dict:
    if not annotations_path.exists():
        raise FileNotFoundError(f"Missing COCO annotations at {annotations_path}")
    return json.loads(annotations_path.read_text(encoding="utf-8"))


def _load_ocr_payload(ocr_path: Path) -> Dict[str, List]:
    if not ocr_path.exists():
        return {"bboxes": [], "texts": [], "labels": []}
    payload = json.loads(ocr_path.read_text(encoding="utf-8"))
    content = payload.get("content_ann", {})
    return {
        "bboxes": content.get("bboxes", []),
        "texts": content.get("texts", []),
        "labels": content.get("labels", []),
    }


def _iteration_generator(
    split_name: str,
    data_root: Path,
    ann_root: Path,
    ocr_root: Path,
) -> Iterator[Dict]:
    annotations = _load_coco_annotations(ann_root / f"{split_name}.json")
    image_index = {int(img["id"]): img for img in annotations.get("images", [])}
    annotations_by_image: Dict[int, List[Dict]] = defaultdict(list)
    for ann in annotations.get("annotations", []):
        annotations_by_image[int(ann["image_id"])] += [ann]

    images_dir = data_root / split_name / "images"
    ocr_dir = ocr_root / split_name
    for image_id, image_meta in tqdm(image_index.items(), desc=f"Preparing {split_name}"):
        file_name = image_meta["file_name"]
        # file_name might be a full path like "data/train/images/xxx.png" or just "xxx.png"
        # Convert to Path and extract just the filename
        image_filename = Path(file_name).name
        image_path = images_dir / image_filename
        if not image_path.exists():
            raise FileNotFoundError(f"Image referenced in annotations is missing: {image_path}")
        ocr_payload = _load_ocr_payload(ocr_dir / f"{Path(image_filename).stem}.json")
        record = {
            "id": int(image_id),
            "file_name": image_filename,  # Use just the filename for consistency
            "width": int(image_meta["width"]),
            "height": int(image_meta["height"]),
            "image": {"path": str(image_path), "bytes": image_path.read_bytes()},
            "annotations": json.dumps(annotations_by_image.get(image_id, []), ensure_ascii=False),
            "text_bboxes": json.dumps(ocr_payload["bboxes"], ensure_ascii=False),
            "texts": json.dumps(ocr_payload["texts"], ensure_ascii=False),
            "text_labels": json.dumps(ocr_payload["labels"], ensure_ascii=False),
        }
        yield record


def build_dataset(split_name: str, data_root: Path) -> Dataset:
    annotations_root = data_root / "annotations" / "m2doc_coco"
    ocr_root = data_root / "annotations" / "ocr_annos"
    features = Features(
        {
            "id": Value("int64"),
            "file_name": Value("string"),
            "width": Value("int32"),
            "height": Value("int32"),
            "image": Image(),
            "annotations": Value("string"),
            "text_bboxes": Value("string"),
            "texts": Value("string"),
            "text_labels": Value("string"),
        }
    )
    return Dataset.from_generator(
        _iteration_generator,
        features=features,
        gen_kwargs={
            "split_name": split_name,
            "data_root": data_root,
            "ann_root": annotations_root,
            "ocr_root": ocr_root,
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload local dataset to Hugging Face Hub")
    parser.add_argument("--data-root", default="data", type=Path, help="Root directory containing images and annotations")
    parser.add_argument("--repo-id", required=True, help="Target dataset repository on the Hugging Face Hub")
    parser.add_argument("--train-remote", default="train", help="Remote split name for training data")
    parser.add_argument("--val-remote", default="validation", help="Remote split name for validation data")
    parser.add_argument("--test-remote", default="test", help="Remote split name for test data")
    parser.add_argument("--skip-test", action="store_true", help="Skip uploading the test split")
    parser.add_argument("--push", action="store_true", help="Push the dataset to the Hub")
    parser.add_argument("--private", action="store_true", help="Create the dataset as a private repository")
    parser.add_argument("--revision", default="main", help="Target git revision on the Hub")
    parser.add_argument("--token", default=None, help="Explicit Hugging Face token value")
    parser.add_argument("--token-env", default="HF_TOKEN", help="Environment variable containing the token")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data_root.resolve()

    if not data_root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {data_root}")

    dataset_dict = DatasetDict()
    dataset_dict[args.train_remote] = build_dataset("train", data_root)
    dataset_dict[args.val_remote] = build_dataset("val", data_root)
    if not args.skip_test:
        dataset_dict[args.test_remote] = build_dataset("test", data_root)

    token = args.token or os.getenv(args.token_env) or os.getenv("HF_TOKEN")

    if args.push:
        dataset_dict.push_to_hub(
            args.repo_id,
            private=args.private,
            token=token,
            revision=args.revision,
        )
        print(f"✅ Dataset pushed to https://huggingface.co/datasets/{args.repo_id}")
    else:
        print("Dataset prepared but not pushed. Use --push to upload to the Hugging Face Hub.")


if __name__ == "__main__":
    main()
