"""Command-line entry point for M2Doc inference with HuggingFace checkpoint support."""
# python infer.py data_infer/p31.png --local-checkpoint work_dirs/m2doc_finetune/best_coco_bbox_mAP_50_epoch_0.pth --local-config work_dirs/m2doc_finetune/dino-4scale_w_m2doc_r50_vi_10class.py --threshold 0.3 --output output/test_threshold_0.3.png
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from src.cli import load_project_config
from src.core.paths import ProjectPaths
from src.inference.pipeline import InferenceConfig, run_quick_test, run_standard_pipeline


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run M2Doc document layout inference with HuggingFace checkpoint support"
    )
    parser.add_argument(
        "image",
        type=Path,
        nargs="?",
        help="Path to input image (required unless --quick-test is used)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        help="Path to output visualization (default: output/result.png)",
    )
    parser.add_argument(
        "--config-yaml",
        type=Path,
        default=Path("config.yml"),
        help="Path to the YAML configuration file (default: config.yml)",
    )
    parser.add_argument(
        "--model",
        type=str,
        help="Model identifier (overrides config default)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        help="Confidence threshold for visualization (overrides config default)",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU inference even if CUDA is available",
    )
    parser.add_argument(
        "--quick-test",
        action="store_true",
        help="Run the built-in demo on the sample document",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        help="Use specific checkpoint from HuggingFace (e.g., 'best_coco_bbox_mAP_50_epoch_11.pth')",
    )
    parser.add_argument(
        "--hf-repo",
        type=str,
        help="HuggingFace repository ID (overrides config, e.g., 'username/repo')",
    )
    parser.add_argument(
        "--local-checkpoint",
        type=Path,
        help="Use local checkpoint file instead of downloading",
    )
    parser.add_argument(
        "--local-config",
        type=Path,
        help="Use local model config file (e.g., for finetuned models with different classes)",
    )
    return parser.parse_args()


def download_checkpoint_from_hf(
    repo_id: str,
    checkpoint_name: Optional[str] = None,
    folder: str = "checkpoint",
    cache_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Download checkpoint from HuggingFace Hub.
    
    Args:
        repo_id: HuggingFace repository ID
        checkpoint_name: Specific checkpoint filename (finds best if None)
        folder: Folder in repo containing checkpoints
        cache_dir: Local cache directory
        
    Returns:
        Path to downloaded checkpoint or None if failed
    """
    try:
        from huggingface_hub import HfApi, hf_hub_download
        import fnmatch
    except ImportError:
        print("❌ Error: huggingface_hub not installed")
        print("Install with: pip install huggingface_hub")
        return None
    
    print(f"🔍 Searching for checkpoint in HuggingFace repo: {repo_id}")
    
    try:
        api = HfApi()
        
        # List all files in repository
        repo_files = api.list_repo_files(repo_id=repo_id, repo_type="model")
        
        # Filter checkpoint files
        prefix = f"{folder}/" if folder else ""
        checkpoint_files = []
        
        for file_path in repo_files:
            if file_path.startswith(prefix) and file_path.endswith(".pth"):
                checkpoint_files.append(file_path)
        
        if not checkpoint_files:
            print(f"❌ No checkpoint files found in {repo_id}/{folder}")
            return None
        
        # Find specific checkpoint or best checkpoint
        if checkpoint_name:
            # Look for exact match
            target_file = f"{prefix}{checkpoint_name}"
            if target_file not in checkpoint_files:
                print(f"❌ Checkpoint '{checkpoint_name}' not found in repo")
                print(f"Available checkpoints:")
                for f in checkpoint_files:
                    print(f"  - {f.split('/')[-1]}")
                return None
            selected_file = target_file
        else:
            # Find best checkpoint (pattern: best_*.pth)
            best_checkpoints = [
                f for f in checkpoint_files 
                if "best" in f.split("/")[-1].lower()
            ]
            
            if best_checkpoints:
                selected_file = best_checkpoints[0]
                print(f"📦 Found best checkpoint: {selected_file.split('/')[-1]}")
            else:
                # Use most recent checkpoint
                selected_file = checkpoint_files[-1]
                print(f"📦 Using checkpoint: {selected_file.split('/')[-1]}")
        
        # Download checkpoint
        print(f"⬇️  Downloading from HuggingFace Hub...")
        
        local_dir = cache_dir or Path("checkpoints_cache")
        local_dir.mkdir(parents=True, exist_ok=True)
        
        local_path = hf_hub_download(
            repo_id=repo_id,
            filename=selected_file,
            repo_type="model",
            local_dir=local_dir,
        )
        
        downloaded_path = Path(local_path)
        print(f"✅ Downloaded to: {downloaded_path}")
        
        return downloaded_path
        
    except Exception as e:
        print(f"❌ Failed to download checkpoint: {e}")
        return None


def get_model_config_path(
    base_dir: Path,
    model_choice: str,
    models_config: dict,
) -> Optional[Path]:
    """Get model configuration file path.
    
    Args:
        base_dir: Project base directory
        model_choice: Selected model identifier
        models_config: Models configuration dict
        
    Returns:
        Path to model config file or None
    """
    model_cfg = models_config.get(model_choice)
    if not model_cfg:
        print(f"❌ Model '{model_choice}' not found in config")
        return None
    
    config_rel = model_cfg.get("config")
    if not config_rel:
        print(f"❌ No config path specified for model '{model_choice}'")
        return None
    
    config_path = Path(config_rel)
    if not config_path.is_absolute():
        # Try relative to base_dir
        config_path = base_dir / config_path
    
    # Also try in M2Doc directory
    if not config_path.exists():
        alt_path = base_dir / "M2Doc" / config_rel
        if alt_path.exists():
            config_path = alt_path
    
    if not config_path.exists():
        print(f"❌ Model config not found: {config_path}")
        return None
    
    return config_path


def main() -> None:
    """Main entry point for M2Doc inference."""
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    
    # Resolve config path
    config_path = args.config_yaml
    if not config_path.is_absolute():
        config_path = (base_dir / config_path).resolve()
    
    # Load configuration
    try:
        raw_config = load_project_config(config_path)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"❌ Failed to load configuration: {exc}") from exc
    
    inference_settings = raw_config.get("inference", {})
    if not isinstance(inference_settings, dict):
        raise ValueError("'inference' section in config.yml must be a mapping.")
    
    hf_settings = raw_config.get("huggingface", {})
    
    # Get configuration values with command-line overrides
    model_choice = args.model or inference_settings.get("default_model", "dino_r50")
    threshold = args.threshold or inference_settings.get("confidence_threshold", 0.3)
    use_gpu = not args.cpu and inference_settings.get("use_gpu", True)
    
    # Handle checkpoint
    checkpoint_path: Optional[Path] = None
    
    if args.local_checkpoint:
        # Use local checkpoint
        checkpoint_path = args.local_checkpoint
        if not checkpoint_path.exists():
            raise SystemExit(f"❌ Local checkpoint not found: {checkpoint_path}")
        print(f"📦 Using local checkpoint: {checkpoint_path}")
    else:
        # Download from HuggingFace
        hf_repo = args.hf_repo or hf_settings.get("repo_id")
        
        if not hf_repo:
            raise SystemExit(
                "❌ No HuggingFace repository specified.\n"
                "Use --hf-repo argument or set 'huggingface.repo_id' in config.yml"
            )
        
        hf_folder = hf_settings.get("folder", "checkpoint")
        cache_dir = base_dir / "checkpoints_cache"
        
        checkpoint_path = download_checkpoint_from_hf(
            repo_id=hf_repo,
            checkpoint_name=args.checkpoint,
            folder=hf_folder,
            cache_dir=cache_dir,
        )
        
        if checkpoint_path is None:
            raise SystemExit("❌ Failed to download checkpoint from HuggingFace")
    
    # Get model config path
    if args.local_config:
        # Use explicitly provided config file
        config_file_path = args.local_config
        if not config_file_path.exists():
            raise SystemExit(f"❌ Local config not found: {config_file_path}")
        print(f"📝 Using local config: {config_file_path}")
    else:
        # Get config from models configuration
        models_config = inference_settings.get("models", {})
        config_file_path = get_model_config_path(base_dir, model_choice, models_config)
        
        if config_file_path is None:
            raise SystemExit(f"❌ Could not find config for model '{model_choice}'")
    
    # Setup paths
    paths = ProjectPaths.from_base(base_dir)
    
    # Load model
    print(f"\n{'='*60}")
    print("M2Doc Document Layout Analysis - Inference")
    print(f"{'='*60}")
    print(f"Model: {model_choice}")
    print(f"Config: {config_file_path.name}")
    print(f"Checkpoint: {checkpoint_path.name}")
    print(f"Device: {'CUDA' if use_gpu else 'CPU'}")
    print(f"Threshold: {threshold}")
    print(f"{'='*60}\n")
    
    # Import required modules
    import sys
    if str(paths.mmdet_dir) not in sys.path:
        sys.path.insert(0, str(paths.mmdet_dir))
    
    from src.models import load_mmdet_model
    from src.inference.detector import run_inference
    from src.ocr_compat import extract_text_bboxes
    from src.visualization import visualize_results
    
    device = "cuda" if use_gpu else "cpu"
    
    try:
        import torch
        if use_gpu and not torch.cuda.is_available():
            print("⚠️  CUDA not available, falling back to CPU")
            device = "cpu"
    except ImportError:
        pass
    
    # Load model
    print("📦 Loading model...")
    model = load_mmdet_model(config_file_path, checkpoint_path, device)
    
    if model is None:
        raise SystemExit("❌ Failed to load model")
    
    print("✅ Model loaded successfully\n")
    
    # Get image path
    if args.quick_test:
        # Quick test mode: use demo image from config
        quick_test_cfg = inference_settings.get("quick_test", {})
        image_path = Path(quick_test_cfg.get("image", "data_infer/p31.png"))
        if not image_path.is_absolute():
            image_path = base_dir / image_path
        
        if args.output:
            output_path = args.output
        else:
            output_path = Path(quick_test_cfg.get("output_path", "output/p31.png"))
            if not output_path.is_absolute():
                output_path = base_dir / output_path
    else:
        # Regular mode: use provided image path
        if not args.image:
            raise SystemExit(
                "❌ Error: Image path is required.\n"
                "Usage: python infer.py <image_path> [options]\n"
                "   or: python infer.py --quick-test"
            )
        
        image_path = args.image
        if not image_path.is_absolute():
            image_path = Path.cwd() / image_path
        
        if args.output:
            output_path = args.output
        else:
            # Generate output filename based on input
            output_name = f"{image_path.stem}_result{image_path.suffix}"
            output_path = base_dir / "output" / output_name
    
    if not image_path.exists():
        raise SystemExit(f"❌ Image not found: {image_path}")
    
    print(f"📷 Processing image: {image_path}")
    
    # Run OCR
    languages = tuple(inference_settings.get("languages", ["en", "vi"]))
    ocr_callable = lambda path: extract_text_bboxes(
        path,
        languages=languages,
        use_gpu=use_gpu,
    )
    
    # Run inference
    print("🔍 Running inference...")
    boxes, scores, labels = run_inference(
        model,
        image_path,
        device=device,
        ocr_callable=ocr_callable,
    )
    
    # Visualize results
    print("🎨 Generating visualization...")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    visualize_results(
        image_path,
        boxes,
        scores,
        labels,
        threshold=threshold,
        output_path=output_path,
    )
    
    print(f"\n{'='*60}")
    print(f"✅ Inference completed successfully!")
    print(f"📁 Output saved to: {output_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
