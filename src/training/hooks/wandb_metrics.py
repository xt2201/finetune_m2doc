"""WandB metrics table logging hook."""
from __future__ import annotations

from typing import Optional

from mmengine.hooks import Hook
from mmengine.logging import print_log

from mmdet.registry import HOOKS


@HOOKS.register_module()
class WandbMetricsTableHook(Hook):
    """Log detailed per-class metrics table to Weights & Biases after validation."""

    priority = "LOW"

    def __init__(self, interval: int = 1) -> None:
        self.interval = max(1, interval)
        self._enabled = False
        self._val_counter = 0

    def before_train(self, runner) -> None:  # type: ignore[override]
        try:
            import wandb  # type: ignore
        except ImportError:
            print_log("wandb is not installed; WandbMetricsTableHook disabled", logger=runner.logger)
            return

        self._wandb = wandb  # type: ignore[attr-defined]
        if not wandb.run:
            print_log("wandb run not initialised; metrics table logging disabled", logger=runner.logger)
            return
        self._enabled = True

    def after_val_epoch(self, runner, metrics: Optional[dict] = None) -> None:  # type: ignore[override]
        if not self._enabled or metrics is None:
            return

        self._val_counter += 1
        if self._val_counter % self.interval != 0:
            return

        # Extract class names from dataset
        class_names = self._get_class_names(runner)
        if not class_names:
            return

        # Build metrics table
        table_data = []
        
        # Overall metrics (first row)
        overall_map = metrics.get("coco/bbox_mAP", 0.0)
        overall_map50 = metrics.get("coco/bbox_mAP_50", 0.0)
        overall_map75 = metrics.get("coco/bbox_mAP_75", 0.0)
        
        table_data.append({
            "category": "overall",
            "mAP": overall_map,
            "mAP_50": overall_map50,
            "mAP_75": overall_map75,
        })

        # Per-class metrics
        for class_name in class_names:
            # MMDetection uses class names in metric keys, not indices
            map_key = f"coco/bbox_mAP_{class_name}"
            map50_key = f"coco/bbox_mAP_50_{class_name}"
            map75_key = f"coco/bbox_mAP_75_{class_name}"
            
            class_map = metrics.get(map_key, 0.0)
            class_map50 = metrics.get(map50_key, 0.0)
            class_map75 = metrics.get(map75_key, 0.0)
            
            table_data.append({
                "category": class_name,
                "mAP": class_map,
                "mAP_50": class_map50,
                "mAP_75": class_map75,
            })

        # Create WandB table
        columns = ["category", "mAP", "mAP_50", "mAP_75"]
        wandb_table = self._wandb.Table(columns=columns, data=[
            [row["category"], row["mAP"], row["mAP_50"], row["mAP_75"]]
            for row in table_data
        ])

        # Use current iteration as step - always monotonically increasing
        # Log table to WandB
        self._wandb.log({
            "metrics_table": wandb_table,
            "metrics_table_epoch": runner.epoch,
        }, step=int(runner.iter))

    def _get_class_names(self, runner) -> list[str]:
        """Extract class names from validation dataset."""
        try:
            val_dataloader = runner.val_dataloader
            if hasattr(val_dataloader, "dataset"):
                dataset = val_dataloader.dataset
                if hasattr(dataset, "metainfo") and "classes" in dataset.metainfo:
                    return list(dataset.metainfo["classes"])
                if hasattr(dataset, "CLASSES"):
                    return list(dataset.CLASSES)
        except Exception:
            pass
        return []
