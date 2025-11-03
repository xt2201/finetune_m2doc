"""Batch inference script using best checkpoint on test_vlm folder."""
import os
import sys
from pathlib import Path
from datetime import datetime

# Fix PyTorch 2.6+ weights_only=True issue
import torch
_original_torch_load = torch.load

def _patched_torch_load(f, map_location=None, pickle_module=None, *, weights_only=None, **kwargs):
    """Patched torch.load that forces weights_only=False for local .pth files."""
    if isinstance(f, str) and f.endswith('.pth'):
        weights_only = False
    return _original_torch_load(f, map_location=map_location, pickle_module=pickle_module, 
                                weights_only=weights_only, **kwargs)

torch.load = _patched_torch_load

import cv2
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SRC_ROOT = PROJECT_ROOT / "src"
if SRC_ROOT.exists() and str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

MMDET_ROOT = PROJECT_ROOT / "M2Doc" / "mmdetection"
if MMDET_ROOT.exists():
    if str(MMDET_ROOT) in sys.path:
        sys.path.remove(str(MMDET_ROOT))
    sys.path.insert(0, str(MMDET_ROOT))

from mmengine.config import Config
from mmdet.apis import init_detector, inference_detector
from mmdet.registry import VISUALIZERS
from mmdet.utils import register_all_modules


def find_best_checkpoint(work_dir: Path) -> Path:
    """Find the best checkpoint in work_dir."""
    best_ckpts = list(work_dir.glob("best_coco_bbox_mAP_50_epoch_*.pth"))
    if not best_ckpts:
        raise FileNotFoundError(f"No best checkpoint found in {work_dir}")
    
    # Sort by epoch number and get the latest
    best_ckpts.sort(key=lambda p: int(p.stem.split('_')[-1]))
    return best_ckpts[-1]


def visualize_detection(model, image_path: Path, output_path: Path, score_thr: float = 0.3):
    """Run inference and save visualization."""
    # Read image
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"[ERROR] Cannot read image: {image_path}")
        return False
    
    # Convert BGR to RGB for inference
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Run inference (handle potential OCR requirement)
    try:
        result = inference_detector(model, img_rgb)
    except KeyError as e:
        # If OCR is required but not available, create dummy OCR data
        if 'text_bboxes' in str(e):
            # Create a data dict with empty OCR annotations
            from mmengine.structures import InstanceData
            data = dict(
                img=img_rgb,
                img_shape=img_rgb.shape[:2],
                ori_shape=img_rgb.shape[:2],
                text_bboxes=[],  # Empty OCR boxes
                text_texts=[],   # Empty OCR texts
            )
            result = inference_detector(model, data)
        else:
            raise
    
    # Initialize visualizer
    visualizer = VISUALIZERS.build(model.cfg.visualizer)
    visualizer.dataset_meta = model.dataset_meta
    
    # Draw predictions on BGR image for visualization
    visualizer.add_datasample(
        name=image_path.stem,
        image=img,  # Use BGR image for cv2 compatibility
        data_sample=result,
        draw_gt=False,
        show=False,
        wait_time=0,
        out_file=str(output_path),
        pred_score_thr=score_thr,
    )
    
    return True


def main():
    # Paths
    work_dir = PROJECT_ROOT / "work_dirs" / "m2doc_finetune"
    input_dir = PROJECT_ROOT / "data_infer" / "test_vlm"
    output_dir = PROJECT_ROOT / "output" / "inference_test_vlm"
    
    # Find best checkpoint
    print("=" * 80)
    print("Finding best checkpoint...")
    checkpoint_path = find_best_checkpoint(work_dir)
    print(f"Using checkpoint: {checkpoint_path}")
    print(f"Checkpoint size: {checkpoint_path.stat().st_size / 1024 / 1024:.1f} MB")
    
    # Load config
    config_path = work_dir / "final_config.py"
    if not config_path.exists():
        config_path = PROJECT_ROOT / "M2Doc" / "mmdetection" / "m2doc_config" / "dino-4scale_w_m2doc_r50_vi_10class.py"
    
    print(f"Using config: {config_path}")
    
    # Register all modules
    register_all_modules()
    
    # Initialize model
    print("\nInitializing model...")
    cfg = Config.fromfile(str(config_path))
    model = init_detector(cfg, str(checkpoint_path), device='cuda:0')
    print("Model loaded successfully!")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_subdir = output_dir / timestamp
    output_subdir.mkdir(parents=True, exist_ok=True)
    
    # Get all images
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    image_files = [
        f for f in input_dir.iterdir()
        if f.is_file() and f.suffix.lower() in image_extensions
    ]
    
    if not image_files:
        print(f"\n[ERROR] No images found in {input_dir}")
        return
    
    print(f"\nFound {len(image_files)} images in {input_dir}")
    print(f"Output directory: {output_subdir}")
    print("=" * 80)
    
    # Process each image
    score_threshold = 0.3
    success_count = 0
    
    for img_path in tqdm(image_files, desc="Processing images"):
        output_path = output_subdir / f"{img_path.stem}_detected{img_path.suffix}"
        
        try:
            if visualize_detection(model, img_path, output_path, score_thr=score_threshold):
                success_count += 1
        except Exception as e:
            print(f"\n[ERROR] Failed to process {img_path.name}: {e}")
            continue
    
    # Summary
    print("\n" + "=" * 80)
    print("INFERENCE SUMMARY")
    print("=" * 80)
    print(f"Total images: {len(image_files)}")
    print(f"Successfully processed: {success_count}")
    print(f"Failed: {len(image_files) - success_count}")
    print(f"Score threshold: {score_threshold}")
    print(f"Results saved to: {output_subdir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
