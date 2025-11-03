"""Checkpoint management utilities for training.

This module handles checkpoint operations:
- Finding best checkpoints locally
- Downloading checkpoints from HuggingFace Hub
- Validating checkpoint state
- Resume logic and checkpoint metadata
"""
from __future__ import annotations

import fnmatch
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from mmengine.config import Config
from mmengine.runner import CheckpointLoader

from .config import get_max_epochs


def find_best_checkpoint(work_dir: Path, pattern: str = "best_*.pth") -> Optional[Path]:
    """Find the most recent checkpoint matching pattern in work directory.
    
    Args:
        work_dir: Work directory to search
        pattern: Glob pattern for checkpoint files
        
    Returns:
        Path to most recent matching checkpoint, or None if not found
    """
    candidates = sorted(work_dir.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def download_checkpoint_from_huggingface(
    hf_cfg: Dict[str, Any],
    work_dir: Path,
    pattern: str = "best_*.pth",
    prefer_latest: bool = True,
) -> Optional[Path]:
    """Download best checkpoint from HuggingFace Hub if not available locally.
    
    Args:
        hf_cfg: HuggingFace configuration dictionary
        work_dir: Local work directory where checkpoint should be saved
        pattern: Glob pattern to match checkpoint files
        prefer_latest: If True, prefer epoch_*.pth with highest epoch number
        
    Returns:
        Path to downloaded checkpoint or None if download failed
    """
    if not hf_cfg or not hf_cfg.get("repo_id"):
        return None
        
    try:
        from huggingface_hub import HfApi, hf_hub_download
        import re
        
        repo_id = hf_cfg["repo_id"]
        repo_type = hf_cfg.get("repo_type", "model")
        revision = hf_cfg.get("revision", "main")
        folder = hf_cfg.get("folder", "checkpoint")
        
        print(f"[checkpoint] Checking HuggingFace repo '{repo_id}' for checkpoints...")
        
        api = HfApi()
        
        # List all files in the repository
        try:
            repo_files = api.list_repo_files(
                repo_id=repo_id,
                repo_type=repo_type,
                revision=revision,
            )
        except Exception as e:
            print(f"[checkpoint] Could not access HuggingFace repo: {e}")
            return None
        
        # Filter checkpoint files
        checkpoint_files = []
        prefix = f"{folder}/" if folder else ""
        
        # First try to find epoch_*.pth files if prefer_latest is True
        if prefer_latest:
            epoch_pattern = "epoch_*.pth"
            for file_path in repo_files:
                if file_path.startswith(prefix):
                    filename = file_path[len(prefix):]
                    if fnmatch.fnmatch(filename, epoch_pattern):
                        # Extract epoch number
                        match = re.search(r'epoch_(\d+)\.pth', filename)
                        if match:
                            epoch_num = int(match.group(1))
                            checkpoint_files.append((file_path, epoch_num, filename))
            
            if checkpoint_files:
                # Sort by epoch number (descending) and take the highest
                checkpoint_files.sort(key=lambda x: x[1], reverse=True)
                checkpoint_file, epoch_num, filename = checkpoint_files[0]
                print(f"[checkpoint] Found latest epoch checkpoint: {filename} (epoch {epoch_num})")
            else:
                print(f"[checkpoint] No epoch_*.pth found, falling back to pattern '{pattern}'")
                checkpoint_files = []
        
        # If no epoch checkpoints found, use the provided pattern
        if not checkpoint_files:
            for file_path in repo_files:
                if file_path.startswith(prefix):
                    filename = file_path[len(prefix):]
                    if fnmatch.fnmatch(filename, pattern):
                        checkpoint_files.append((file_path, 0, filename))
            
            if not checkpoint_files:
                print(f"[checkpoint] No checkpoint matching pattern '{pattern}' found in HuggingFace repo.")
                return None
            
            checkpoint_file, _, filename = checkpoint_files[0]
        
        print(f"[checkpoint] Downloading checkpoint '{filename}' from HuggingFace...")
        
        # Download to work_dir
        local_path = hf_hub_download(
            repo_id=repo_id,
            filename=checkpoint_file,
            repo_type=repo_type,
            revision=revision,
            local_dir=work_dir,
            local_dir_use_symlinks=False,
        )
        
        downloaded_path = Path(local_path)
        
        # If file was downloaded to a subdirectory, move it to work_dir root
        if folder and downloaded_path.parent.name == folder:
            target_path = work_dir / downloaded_path.name
            if not target_path.exists():
                shutil.move(str(downloaded_path), str(target_path))
                downloaded_path = target_path
                print(f"[checkpoint] Moved checkpoint to {target_path}")
        
        print(f"[checkpoint] Successfully downloaded checkpoint to {downloaded_path}")
        return downloaded_path
        
    except ImportError:
        print("[checkpoint] huggingface_hub library not available, skipping HF download.")
        return None
    except Exception as e:
        print(f"[checkpoint] Failed to download checkpoint from HuggingFace: {e}")
        return None


def load_checkpoint_meta(checkpoint_path: Path) -> Dict[str, Any]:
    """Load checkpoint metadata.
    
    Args:
        checkpoint_path: Path to checkpoint file
        
    Returns:
        Metadata dictionary, empty dict if loading fails
    """
    try:
        checkpoint = CheckpointLoader.load_checkpoint(str(checkpoint_path), map_location="cpu")
    except Exception:
        return {}
    meta = checkpoint.get("meta")
    return meta if isinstance(meta, dict) else {}


def get_checkpoint_best_score(checkpoint_path: Path) -> Optional[float]:
    """Get best score from checkpoint.
    
    The best score is stored in message_hub.runtime_info.best_score by MMEngine's CheckpointHook.
    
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


def get_checkpoint_validation_metrics(checkpoint_path: Path) -> Dict[str, float]:
    """Extract all validation metrics from checkpoint.
    
    Validation metrics are stored in message_hub.log_scalars as HistoryBuffer objects.
    This function extracts the latest value from each validation metric.
    
    Args:
        checkpoint_path: Path to checkpoint file
        
    Returns:
        Dictionary mapping metric names to their latest values
    """
    metrics = {}
    
    try:
        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        message_hub = ckpt.get("message_hub", {})
        log_scalars = message_hub.get("log_scalars", {})
        
        if not isinstance(log_scalars, dict):
            return metrics
        
        for key, value in log_scalars.items():
            # Only extract validation metrics (start with 'val/')
            if not key.startswith("val/"):
                continue
            
            # Get the latest value from HistoryBuffer
            try:
                if hasattr(value, "current"):
                    latest_val = value.current()
                elif hasattr(value, "_log_history") and value._log_history:
                    latest_val = value._log_history[-1][0]
                else:
                    continue
                
                # Clean up metric name (remove 'val/' prefix)
                metric_name = key.replace("val/", "")
                metrics[metric_name] = float(latest_val)
                
            except (AttributeError, IndexError, TypeError, ValueError):
                continue
    
    except Exception:
        pass
    
    return metrics


def print_checkpoint_summary(checkpoint_path: Path) -> None:
    """Print a summary of checkpoint metrics.
    
    Args:
        checkpoint_path: Path to checkpoint file
    """
    print(f"\n{'='*60}")
    print(f"Checkpoint: {checkpoint_path.name}")
    print(f"{'='*60}")
    
    # Get basic metadata
    meta = load_checkpoint_meta(checkpoint_path)
    if meta:
        print(f"  Epoch: {meta.get('epoch', 'unknown')}")
        print(f"  Iteration: {meta.get('iter', 'unknown')}")
    
    # Get best score
    best_score = get_checkpoint_best_score(checkpoint_path)
    if best_score is not None:
        print(f"  Best Score: {best_score:.4f}")
    
    # Get validation metrics
    metrics = get_checkpoint_validation_metrics(checkpoint_path)
    if metrics:
        print(f"\n  Latest Validation Metrics:")
        
        # Show mAP metrics first
        mAP_metrics = {k: v for k, v in metrics.items() if 'mAP' in k}
        if mAP_metrics:
            print(f"    mAP Metrics:")
            for key in sorted(mAP_metrics.keys()):
                print(f"      {key:30s}: {mAP_metrics[key]:.4f}")
    
    print(f"{'='*60}\n")


def checkpoint_completed_training(checkpoint_path: Path, max_epochs: Optional[int]) -> bool:
    """Check if checkpoint has completed training for the specified epochs.
    
    Args:
        checkpoint_path: Path to checkpoint file
        max_epochs: Maximum training epochs
        
    Returns:
        True if checkpoint has finished training, False otherwise
    """
    if max_epochs is None:
        return False
    meta = load_checkpoint_meta(checkpoint_path)
    finished_epoch = meta.get("epoch")
    if finished_epoch is None:
        return False
    try:
        return int(finished_epoch) >= int(max_epochs)
    except (TypeError, ValueError):
        return False


def resolve_resume(
    cfg: Config,
    training_cfg: Dict[str, Any],
    work_dir: Path,
    hf_cfg: Optional[Dict[str, Any]] = None,
) -> None:
    """Resolve which checkpoint to resume from.
    
    This function handles the logic for finding and validating checkpoints for resume:
    1. Check explicit resume_from path
    2. Check latest.pth in work_dir
    3. Check best_*.pth in work_dir if resume_from_best is enabled
    4. Download from HuggingFace if resume_from_best is enabled and no local checkpoint
    5. Validate checkpoint hasn't completed training
    
    Args:
        cfg: MMEngine configuration object
        training_cfg: Training configuration dictionary
        work_dir: Work directory path
        hf_cfg: HuggingFace configuration dictionary
    """
    resume_requested = bool(training_cfg.get("resume", False))
    resume_from_best = bool(training_cfg.get("resume_from_best", False))
    explicit_resume = training_cfg.get("resume_from")
    candidate_paths: list[Path] = []

    if explicit_resume:
        explicit_path = Path(explicit_resume)
        if not explicit_path.is_absolute():
            explicit_path = work_dir / explicit_path
        candidate_paths.append(explicit_path)

    latest_ckpt = work_dir / "latest.pth"
    if resume_requested:
        candidate_paths.append(latest_ckpt)
    
    # If resume_from_best is enabled, also check for local best_*.pth files
    # This prioritizes local best checkpoints over downloading from HuggingFace
    if resume_requested and resume_from_best:
        pattern = training_cfg.get("best_checkpoint_glob", "best_*.pth")
        local_best = find_best_checkpoint(work_dir, pattern)
        if local_best:
            candidate_paths.append(local_best)

    chosen_path: Optional[Path] = None
    for path in candidate_paths:
        if path.exists():
            chosen_path = path.resolve()
            print(f"[checkpoint] Found local checkpoint: {chosen_path.name}")
            break

    # If no local checkpoint found and resume_from_best is enabled, try downloading from HuggingFace
    if chosen_path is None and resume_requested and resume_from_best:
        if hf_cfg:
            pattern = training_cfg.get("best_checkpoint_glob", "best_*.pth")
            # Prefer latest epoch checkpoint from HuggingFace (epoch_7.pth > epoch_5.pth > best_epoch_0.pth)
            downloaded_path = download_checkpoint_from_huggingface(hf_cfg, work_dir, pattern, prefer_latest=True)
            if downloaded_path:
                chosen_path = downloaded_path
            else:
                print(
                    "[checkpoint] Resume requested but no checkpoint found locally or on HuggingFace. "
                    "Training will start fresh."
                )
        else:
            print(
                f"[checkpoint] Resume requested but no checkpoint found under {work_dir}. "
                "Training will start fresh."
            )

    if chosen_path is None:
        cfg.resume = False
        cfg.pop("resume_from", None)
        return

    max_epochs = get_max_epochs(cfg)
    if checkpoint_completed_training(chosen_path, max_epochs):
        print(
            f"[checkpoint] Checkpoint '{chosen_path.name}' already finished {max_epochs} epochs. "
            "Loading weights without resuming to avoid a no-op run."
        )
        cfg.resume = False
        cfg.pop("resume_from", None)
        if cfg.get("load_from") is None:
            cfg.load_from = str(chosen_path)
        return

    # CRITICAL: Remove load_from to prevent conflict with resume_from
    # MMEngine prioritizes load_from from base config over resume_from
    if cfg.get("load_from") is not None:
        print(f"[checkpoint] Removing load_from '{cfg.load_from}' to enable resume")
        cfg.pop("load_from", None)
    
    cfg.resume = True
    cfg.resume_from = str(chosen_path)
    print(f"[checkpoint] Will resume training from '{chosen_path.name}'")



def validate_resume_checkpoint(cfg: Config, work_dir: Path) -> None:
    """Validate resume checkpoint exists and isn't completed.
    
    Args:
        cfg: MMEngine configuration object
        work_dir: Work directory path
    """
    if not cfg.get("resume", False):
        return
    resume_from = cfg.get("resume_from")
    if not resume_from:
        return

    resume_path = Path(resume_from)
    if not resume_path.is_absolute():
        resume_path = work_dir / resume_path
    if not resume_path.exists():
        print(
            f"[checkpoint] Resume checkpoint '{resume_path}' is missing. "
            "Training will continue without resume."
        )
        cfg.resume = False
        cfg.pop("resume_from", None)
        return

    max_epochs = get_max_epochs(cfg)
    if checkpoint_completed_training(resume_path, max_epochs):
        print(
            f"[checkpoint] Resume checkpoint '{resume_path.name}' already reached epoch {max_epochs}. "
            "Disabling resume so training can start a new schedule."
        )
        cfg.resume = False
        cfg.pop("resume_from", None)
        if cfg.get("load_from") is None:
            cfg.load_from = str(resume_path.resolve())
