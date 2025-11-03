"""HuggingFace checkpoint upload hook with metric tracking."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from mmengine.hooks import Hook
from mmengine.logging import print_log

from mmdet.registry import HOOKS


@HOOKS.register_module()
class HuggingFaceCheckpointHook(Hook):
    """Upload checkpoints to HuggingFace Hub when metrics improve.
    
    This hook tracks the best metric value and only uploads checkpoints
    when the current validation metric exceeds the previous best.
    """

    priority = "VERY_LOW"

    def __init__(
        self,
        repo_id: str,
        metric_key: str = "coco/bbox_mAP_50",
        save_optimizer: bool = False,
        folder_name: str = "checkpoint",
        allow_patterns: Optional[list[str]] = None,
        ignore_patterns: Optional[list[str]] = None,
    ) -> None:
        self.repo_id = repo_id
        self.metric_key = metric_key
        self.save_optimizer = save_optimizer
        self.folder_name = folder_name
        self.allow_patterns = allow_patterns
        self.ignore_patterns = ignore_patterns
        self._enabled = False
        self._best_metric: float = -1.0
        self._metric_history_file: Optional[Path] = None

    def before_train(self, runner) -> None:  # type: ignore[override]
        """Initialize HuggingFace Hub API and load metric history."""
        try:
            from huggingface_hub import HfApi  # type: ignore
        except ImportError:
            print_log(
                "huggingface_hub not installed; checkpoint upload disabled. "
                "Run: pip install huggingface_hub",
                logger=runner.logger,
            )
            return

        try:
            self._api = HfApi()  # type: ignore[attr-defined]
            # Test authentication
            self._api.whoami()
            self._enabled = True
            print_log(
                f"HuggingFace checkpoint upload enabled for repo '{self.repo_id}'",
                logger=runner.logger,
            )
        except Exception as e:
            print_log(
                f"HuggingFace authentication failed: {e}. "
                "Run 'huggingface-cli login' to authenticate.",
                logger=runner.logger,
            )
            return

        # Setup metric history tracking
        self._metric_history_file = Path(runner.work_dir) / "hf_metric_history.json"
        self._load_metric_history()

    def _load_metric_history(self) -> None:
        """Load best metric from previous runs."""
        if self._metric_history_file and self._metric_history_file.exists():
            try:
                with open(self._metric_history_file, "r") as f:
                    history = json.load(f)
                    self._best_metric = history.get("best_metric", -1.0)
            except Exception:
                self._best_metric = -1.0
        else:
            self._best_metric = -1.0

    def _save_metric_history(self) -> None:
        """Save current best metric for future runs."""
        if self._metric_history_file:
            try:
                with open(self._metric_history_file, "w") as f:
                    json.dump({"best_metric": self._best_metric}, f)
            except Exception:
                pass

    def after_val_epoch(self, runner, metrics: Optional[dict] = None) -> None:  # type: ignore[override]
        """Upload checkpoint if current metric exceeds best metric."""
        if not self._enabled or metrics is None:
            return

        # Get current metric value
        current_metric = metrics.get(self.metric_key)
        if current_metric is None:
            return

        # Check if this is a new best
        if current_metric <= self._best_metric:
            print_log(
                f"Metric {self.metric_key}={current_metric:.4f} not better than "
                f"best {self._best_metric:.4f}, skipping upload.",
                logger=runner.logger,
            )
            return

        # New best metric found
        print_log(
            f"New best {self.metric_key}: {current_metric:.4f} "
            f"(previous: {self._best_metric:.4f})",
            logger=runner.logger,
        )
        self._best_metric = current_metric
        self._save_metric_history()

        # Upload checkpoint
        self._upload_checkpoint(runner, current_metric, metrics)

    def _create_metrics_table(self, metrics: dict) -> str:
        """Create a markdown table with all metrics per category.
        
        Args:
            metrics: Dictionary containing all validation metrics
            
        Returns:
            Markdown formatted table string
        """
        # Extract per-class metrics
        classes_data = []
        
        # Get overall metrics
        overall_map = metrics.get("coco/bbox_mAP", 0.0)
        overall_map50 = metrics.get("coco/bbox_mAP_50", 0.0)
        overall_map75 = metrics.get("coco/bbox_mAP_75", 0.0)
        
        # Build table header
        table = "| **category** | **mAP** | **mAP_50** | **mAP_75** |\n"
        table += "| --- | --- | --- | --- |\n"
        
        # Add overall row
        table += f"| **overall** | **{overall_map:.3f}** | **{overall_map50:.3f}** | **{overall_map75:.3f}** |\n"
        
        # Add per-class rows
        # Find all class-specific metrics
        class_metrics = {}
        for key, value in metrics.items():
            if key.startswith("coco/") and "_" in key:
                parts = key.split("/")[1].split("_")
                if len(parts) >= 2:
                    # Extract metric type and class name
                    # e.g., "bbox_mAP_50_text" -> metric="mAP_50", class="text"
                    metric_parts = []
                    class_name_parts = []
                    found_class = False
                    
                    for part in parts:
                        if part in ["bbox", "mAP", "mAP50", "mAP75"] or part.isdigit():
                            if not found_class:
                                metric_parts.append(part)
                        else:
                            found_class = True
                            class_name_parts.append(part)
                    
                    if class_name_parts:
                        class_name = "_".join(class_name_parts)
                        metric_type = "_".join(metric_parts).replace("bbox_", "")
                        
                        if class_name not in class_metrics:
                            class_metrics[class_name] = {}
                        class_metrics[class_name][metric_type] = value
        
        # Sort classes alphabetically and add to table
        for class_name in sorted(class_metrics.keys()):
            metrics_dict = class_metrics[class_name]
            map_val = metrics_dict.get("mAP", 0.0)
            map50_val = metrics_dict.get("mAP_50", 0.0)
            map75_val = metrics_dict.get("mAP_75", 0.0)
            table += f"| {class_name} | {map_val:.3f} | {map50_val:.3f} | {map75_val:.3f} |\n"
        
        return table

    def _upload_checkpoint(self, runner, metric_value: float, metrics: dict) -> None:  # type: ignore
        """Upload checkpoint files to HuggingFace Hub."""
        checkpoint_dir = Path(runner.work_dir) / self.folder_name
        
        # Create checkpoint directory if it doesn't exist
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Find latest checkpoint
        latest_ckpt = self._find_latest_checkpoint(runner.work_dir)
        if not latest_ckpt:
            print_log(
                "No checkpoint found to upload",
                logger=runner.logger,
            )
            return

        # Copy checkpoint to upload directory
        import shutil
        target_path = checkpoint_dir / latest_ckpt.name
        if target_path != latest_ckpt:
            shutil.copy2(latest_ckpt, target_path)

        # Also copy config file
        config_file = Path(runner.work_dir) / f"{runner.model.__class__.__name__}.py"
        if config_file.exists():
            shutil.copy2(config_file, checkpoint_dir / "config.py")

        # Create metadata file with all metrics
        metadata = {
            "epoch": runner.epoch,
            "iter": runner.iter,
            "checkpoint_file": latest_ckpt.name,
        }
        
        # Add all COCO metrics
        coco_metrics = [
            "coco/bbox_mAP",
            "coco/bbox_mAP_50", 
            "coco/bbox_mAP_75",
            "coco/bbox_mAP_s",
            "coco/bbox_mAP_m",
            "coco/bbox_mAP_l",
        ]
        for metric_name in coco_metrics:
            if metric_name in metrics:
                metadata[metric_name] = float(metrics[metric_name])
        
        # Add per-class metrics
        per_class_metrics = {}
        for key, value in metrics.items():
            if key.startswith("coco/") and "_" in key:
                parts = key.split("/")[1].split("_")
                if len(parts) >= 2:
                    # Extract class name from metric key
                    # e.g., "coco/bbox_mAP_50_text" -> class="text"
                    metric_parts = []
                    class_name_parts = []
                    found_class = False
                    
                    for part in parts:
                        if part in ["bbox", "mAP", "mAP50", "mAP75"] or part.isdigit():
                            if not found_class:
                                metric_parts.append(part)
                        else:
                            found_class = True
                            class_name_parts.append(part)
                    
                    if class_name_parts:
                        class_name = "_".join(class_name_parts)
                        metric_type = "_".join(metric_parts).replace("bbox_", "")
                        
                        if class_name not in per_class_metrics:
                            per_class_metrics[class_name] = {}
                        per_class_metrics[class_name][metric_type] = float(value)
        
        if per_class_metrics:
            metadata["per_class_metrics"] = per_class_metrics
        
        metadata_file = checkpoint_dir / "metadata.json"
        with open(metadata_file, "w") as f:
            json.dump(metadata, f, indent=2)

        # Create detailed metrics table
        metrics_table = self._create_metrics_table(metrics)
        metrics_table_file = checkpoint_dir / "metrics.md"
        with open(metrics_table_file, "w") as f:
            f.write(f"# Checkpoint Metrics\n\n")
            f.write(f"**Epoch:** {runner.epoch} | **Iteration:** {runner.iter}\n\n")
            f.write(f"## Detailed Metrics\n\n")
            f.write(metrics_table)

        # Upload to HuggingFace Hub
        try:
            print_log(
                f"Uploading checkpoint to HuggingFace Hub: {self.repo_id}",
                logger=runner.logger,
            )
            
            self._api.upload_folder(
                repo_id=self.repo_id,
                folder_path=str(checkpoint_dir),
                path_in_repo=self.folder_name,  # Upload to checkpoint/ folder in repo
                allow_patterns=self.allow_patterns,
                ignore_patterns=self.ignore_patterns,
                commit_message=f"Upload checkpoint with {self.metric_key}={metric_value:.4f}",
            )
            
            print_log(
                f"Successfully uploaded checkpoint to {self.repo_id}",
                logger=runner.logger,
            )
        except Exception as e:
            print_log(
                f"Failed to upload checkpoint: {e}",
                logger=runner.logger,
            )

    def _find_latest_checkpoint(self, work_dir: str) -> Optional[Path]:
        """Find the latest checkpoint file in work directory."""
        work_path = Path(work_dir)
        ckpt_files = list(work_path.glob("*.pth"))
        
        if not ckpt_files:
            return None
        
        # Return most recently modified checkpoint
        return max(ckpt_files, key=lambda p: p.stat().st_mtime)
