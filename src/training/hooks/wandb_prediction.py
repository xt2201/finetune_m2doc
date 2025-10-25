"""WandB prediction visualization hook."""
from __future__ import annotations

import cv2
import torch
from pathlib import Path
from typing import Optional

from mmcv import imread
from mmengine.hooks import Hook
from mmengine.logging import print_log

from mmdet.registry import HOOKS


@HOOKS.register_module()
class WandbPredictionHook(Hook):
    """Run inference on a few samples and push the visualizations to Weights & Biases."""

    priority = "LOW"

    def __init__(
        self,
        num_samples: int = 5,
        score_thr: float = 0.3,
        interval: int = 1,
    ) -> None:
        self.num_samples = max(1, num_samples)
        self.score_thr = score_thr
        self.interval = max(1, interval)
        self._enabled = False
        self._val_counter = 0

    def before_train(self, runner) -> None:  # type: ignore[override]
        try:
            import wandb  # type: ignore
        except ImportError:
            print_log("wandb is not installed; WandbPredictionHook disabled", logger=runner.logger)
            return

        self._wandb = wandb  # type: ignore[attr-defined]
        if not wandb.run:
            print_log("wandb run not initialised; visual logging disabled", logger=runner.logger)
            return
        self._enabled = True

    def after_val_epoch(self, runner, metrics: Optional[dict] = None) -> None:  # type: ignore[override]
        if not self._enabled:
            return

        self._val_counter += 1
        if self._val_counter % self.interval != 0:
            return

        val_dataloader = runner.val_dataloader
        if val_dataloader is None or not hasattr(val_dataloader, "dataset"):
            print_log("WandbPredictionHook: val_dataloader or dataset not found", logger=runner.logger)
            return

        dataset = val_dataloader.dataset
        total_samples = len(dataset)
        if total_samples == 0:
            print_log("WandbPredictionHook: dataset is empty", logger=runner.logger)
            return

        sample_indices = range(0, min(self.num_samples, total_samples))
        logged_images = []
        model = runner.model
        model.eval()

        for idx in sample_indices:
            try:
                # Get data info and prepare input using dataset pipeline
                data_info = dataset.get_data_info(idx)
                img_path = data_info.get("img_path") or data_info.get("img")
                if img_path is None:
                    continue
                
                img_path = str(img_path)
                
                # Use dataset's test pipeline to prepare data (includes OCR loading)
                data = dataset.prepare_data(idx)
                if data is None:
                    continue
                
                # Prepare batch data for model
                data['inputs'] = [data['inputs']]
                data['data_samples'] = [data['data_samples']]
                
                # Run inference through model's test_step
                with torch.no_grad():
                    results = model.test_step(data)
                
                if not results:
                    continue
                    
                result = results[0]
                
                # Load image for visualization
                img = imread(img_path, channel_order="rgb")
                if img is None:
                    continue
                
                # Use runner's visualizer for consistent visualization
                runner.visualizer.add_datasample(
                    name=Path(img_path).name,
                    image=img,
                    data_sample=result,
                    draw_gt=False,
                    pred_score_thr=self.score_thr,
                    show=False,
                )
                
                # Get the drawn image from visualizer
                # Get the drawn image from visualizer
                vis_img = runner.visualizer.get_image()
                
                # Resize all images to same size to prevent WandB warning
                # Use first image size as reference
                if idx == sample_indices[0]:
                    ref_height, ref_width = vis_img.shape[:2]
                else:
                    vis_img = cv2.resize(vis_img, (ref_width, ref_height))

                caption = f"Val Sample {idx} - {Path(img_path).name} (epoch {runner.epoch})"
                logged_images.append(self._wandb.Image(vis_img, caption=caption))
            except Exception as e:
                print_log(
                    f"WandbPredictionHook: Failed to process sample {idx}: {e}",
                    logger=runner.logger,
                    level=40,  # WARNING
                )
                continue

        if logged_images:
            # Use current iteration as step - always monotonically increasing
            # Don't use step_val_iter which can go backwards
            self._wandb.log({"predictions": logged_images}, step=int(runner.iter))

        model.train()
