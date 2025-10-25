"""Utilities for reading checkpoint metadata and metrics.

This module provides functions to extract training information from checkpoint files,
including best scores, validation metrics, and training progress.
"""
# python src/training/checkpoint_info.py work_dirs/m2doc_finetune/best_coco_bbox_mAP_50_epoch_0.pth -v

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch


def load_checkpoint_info(checkpoint_path: Path) -> Dict[str, Any]:
    """Load checkpoint and extract all available information.
    
    Args:
        checkpoint_path: Path to checkpoint file
        
    Returns:
        Dictionary containing checkpoint information
    """
    try:
        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    except Exception as e:
        raise RuntimeError(f"Failed to load checkpoint: {e}") from e
    
    info = {}
    
    # Extract basic metadata
    meta = ckpt.get("meta", {})
    info["epoch"] = meta.get("epoch", "unknown")
    info["iter"] = meta.get("iter", "unknown")
    info["seed"] = meta.get("seed", "unknown")
    info["experiment_name"] = meta.get("experiment_name", "unknown")
    info["mmengine_version"] = meta.get("mmengine_version", "unknown")
    
    # Extract dataset metadata
    dataset_meta = meta.get("dataset_meta", {})
    info["classes"] = dataset_meta.get("classes", [])
    info["num_classes"] = len(info["classes"]) if info["classes"] else "unknown"
    
    # Extract runtime info from message_hub
    message_hub = ckpt.get("message_hub", {})
    runtime_info = message_hub.get("runtime_info", {})
    
    if isinstance(runtime_info, dict):
        info["best_score"] = runtime_info.get("best_score", "N/A")
        info["best_ckpt"] = runtime_info.get("best_ckpt", "N/A")
        info["max_epochs"] = runtime_info.get("max_epochs", "unknown")
        info["max_iters"] = runtime_info.get("max_iters", "unknown")
    
    # Extract validation metrics from message_hub log_scalars
    log_scalars = message_hub.get("log_scalars", {})
    if isinstance(log_scalars, dict):
        val_metrics = extract_validation_metrics(log_scalars)
        info["validation_metrics"] = val_metrics
    
    return info


def extract_validation_metrics(log_scalars: Dict[str, Any]) -> Dict[str, float]:
    """Extract validation metrics from log_scalars.
    
    Args:
        log_scalars: Dictionary of log scalars from checkpoint
        
    Returns:
        Dictionary of validation metrics with their latest values
    """
    metrics = {}
    
    for key, value in log_scalars.items():
        # Only extract validation metrics (start with 'val/')
        if not key.startswith("val/"):
            continue
        
        # Get the latest value from HistoryBuffer
        try:
            if hasattr(value, "current"):
                latest_val = value.current()
            elif hasattr(value, "_log_history") and value._log_history:
                latest_val = value._log_history[-1][0]  # Get the latest value
            else:
                continue
            
            # Clean up metric name (remove 'val/' prefix)
            metric_name = key.replace("val/", "")
            metrics[metric_name] = float(latest_val)
            
        except (AttributeError, IndexError, TypeError, ValueError):
            continue
    
    return metrics


def print_checkpoint_info(checkpoint_path: Path, verbose: bool = True) -> None:
    """Print checkpoint information in a formatted way.
    
    Args:
        checkpoint_path: Path to checkpoint file
        verbose: If True, print detailed validation metrics
    """
    print(f"{'='*70}")
    print(f"Checkpoint Information: {checkpoint_path.name}")
    print(f"{'='*70}\n")
    
    try:
        info = load_checkpoint_info(checkpoint_path)
    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        return
    
    # Print basic information
    print("📋 Basic Information:")
    print(f"  Experiment: {info.get('experiment_name', 'N/A')}")
    print(f"  Epoch: {info.get('epoch', 'N/A')}")
    print(f"  Iteration: {info.get('iter', 'N/A')}")
    print(f"  Max Epochs: {info.get('max_epochs', 'N/A')}")
    print(f"  Max Iterations: {info.get('max_iters', 'N/A')}")
    print(f"  Seed: {info.get('seed', 'N/A')}")
    print(f"  MMEngine Version: {info.get('mmengine_version', 'N/A')}")
    
    # Print dataset information
    print(f"\n📚 Dataset Information:")
    print(f"  Number of Classes: {info.get('num_classes', 'N/A')}")
    classes = info.get('classes', [])
    if classes:
        print(f"  Classes: {', '.join(classes)}")
    
    # Print best score
    print(f"\n🏆 Best Performance:")
    best_score = info.get('best_score', 'N/A')
    if best_score != 'N/A':
        print(f"  Best Score: {best_score:.4f}")
    else:
        print(f"  Best Score: {best_score}")
    best_ckpt = info.get('best_ckpt', 'N/A')
    if best_ckpt != 'N/A':
        print(f"  Best Checkpoint: {Path(best_ckpt).name}")
    
    # Print validation metrics
    val_metrics = info.get('validation_metrics', {})
    if val_metrics and verbose:
        print(f"\n📊 Latest Validation Metrics:")
        
        # Group metrics by category
        mAP_metrics = {}
        class_metrics = {}
        other_metrics = {}
        
        for key, value in sorted(val_metrics.items()):
            if 'mAP' in key:
                mAP_metrics[key] = value
            elif '_precision' in key or '_recall' in key:
                class_metrics[key] = value
            else:
                other_metrics[key] = value
        
        # Print mAP metrics
        if mAP_metrics:
            print("\n  📈 mAP Metrics:")
            for key, value in sorted(mAP_metrics.items()):
                print(f"    {key:30s}: {value:.4f}")
        
        # Print class-wise metrics
        if class_metrics:
            print("\n  🎯 Class-wise Metrics:")
            for key, value in sorted(class_metrics.items()):
                print(f"    {key:30s}: {value:.4f}")
        
        # Print other metrics
        if other_metrics:
            print("\n  ⏱️  Other Metrics:")
            for key, value in sorted(other_metrics.items()):
                print(f"    {key:30s}: {value:.4f}")
    
    elif not verbose and val_metrics:
        print(f"\n📊 Validation Metrics Available: {len(val_metrics)} metrics")
        print("  (Use --verbose or -v flag to see all metrics)")
    
    print(f"\n{'='*70}\n")


def get_best_score_from_checkpoint(checkpoint_path: Path) -> Optional[float]:
    """Get best score from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        
    Returns:
        Best score as float, or None if not available
    """
    try:
        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        message_hub = ckpt.get("message_hub", {})
        runtime_info = message_hub.get("runtime_info", {})
        
        if isinstance(runtime_info, dict):
            best_score = runtime_info.get("best_score")
            if best_score is not None and best_score != "N/A":
                return float(best_score)
    except Exception:
        pass
    
    return None


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Display checkpoint information and metrics"
    )
    parser.add_argument(
        "checkpoint",
        type=Path,
        help="Path to checkpoint file",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Show all validation metrics",
    )
    
    args = parser.parse_args()
    
    if not args.checkpoint.exists():
        print(f"❌ Checkpoint not found: {args.checkpoint}")
        exit(1)
    
    print_checkpoint_info(args.checkpoint, verbose=args.verbose)
