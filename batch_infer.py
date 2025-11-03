"""Batch inference using infer.py on test_vlm folder."""
import os
import subprocess
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

def main():
    # Paths
    project_root = Path(__file__).resolve().parent
    work_dir = project_root / "work_dirs" / "m2doc_finetune"
    input_dir = project_root / "data_infer" / "test_vlm"
    output_dir = project_root / "output" / "inference_test_vlm"
    
    # Find best checkpoint
    print("=" * 80)
    print("Finding best checkpoint...")
    best_ckpts = list(work_dir.glob("best_coco_bbox_mAP_50_epoch_*.pth"))
    if not best_ckpts:
        print(f"[ERROR] No best checkpoint found in {work_dir}")
        return
    
    best_ckpts.sort(key=lambda p: int(p.stem.split('_')[-1]))
    checkpoint_path = best_ckpts[-1]
    
    print(f"Using checkpoint: {checkpoint_path}")
    print(f"Checkpoint size: {checkpoint_path.stat().st_size / 1024 / 1024:.1f} MB")
    
    # Find config
    config_path = work_dir / "dino-4scale_w_m2doc_r50_vi_10class.py"
    if not config_path.exists():
        config_path = work_dir / "final_config.py"
    
    print(f"Using config: {config_path}")
    
    # Create output directory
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
    score_threshold = 0.2
    success_count = 0
    failed_files = []
    
    for img_path in tqdm(image_files, desc="Processing images"):
        output_path = output_subdir / f"{img_path.stem}_detected{img_path.suffix}"
        
        # Build command
        cmd = [
            "python", "infer.py",
            str(img_path),
            "--output", str(output_path),
            "--local-checkpoint", str(checkpoint_path),
            "--local-config", str(config_path),
            "--threshold", str(score_threshold),
        ]
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=60,
                cwd=project_root
            )
            
            if result.returncode == 0 and output_path.exists():
                success_count += 1
            else:
                failed_files.append((img_path.name, result.stderr if result.stderr else "Unknown error"))
        except subprocess.TimeoutExpired:
            failed_files.append((img_path.name, "Timeout (>60s)"))
        except Exception as e:
            failed_files.append((img_path.name, str(e)))
    
    # Summary
    print("\n" + "=" * 80)
    print("INFERENCE SUMMARY")
    print("=" * 80)
    print(f"Total images: {len(image_files)}")
    print(f"Successfully processed: {success_count}")
    print(f"Failed: {len(image_files) - success_count}")
    print(f"Score threshold: {score_threshold}")
    print(f"Results saved to: {output_subdir}")
    
    if failed_files:
        print("\nFailed files:")
        for fname, error in failed_files:
            print(f"  - {fname}: {error[:100]}")
    
    print("=" * 80)


if __name__ == "__main__":
    main()
