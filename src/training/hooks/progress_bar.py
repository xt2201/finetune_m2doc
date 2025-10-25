"""Professional progress bar hook with rich formatting."""
from __future__ import annotations

import sys
from typing import Optional

from mmengine.hooks import Hook
from mmengine.registry import HOOKS

try:
    from rich.console import Console
    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        SpinnerColumn,
        TaskProgressColumn,
        TextColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
    )
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False


@HOOKS.register_module()
class RichProgressBarHook(Hook):
    """Display professional progress bar using Rich library.
    
    Features:
    - Colored progress bar with spinner
    - ETA and elapsed time
    - Current/total iterations
    - Loss and learning rate display
    - Separate bars for training and validation
    """

    priority = "NORMAL"

    def __init__(
        self,
        show_loss: bool = True,
        show_lr: bool = True,
        show_memory: bool = True,
    ) -> None:
        """Initialize progress bar hook.
        
        Args:
            show_loss: Show current loss value
            show_lr: Show current learning rate
            show_memory: Show GPU memory usage
        """
        self.show_loss = show_loss
        self.show_lr = show_lr
        self.show_memory = show_memory
        self._enabled = RICH_AVAILABLE
        
        if not self._enabled:
            return
            
        self.console = Console(file=sys.stderr)
        self.progress: Optional[Progress] = None
        self.train_task_id = None
        self.val_task_id = None

    def before_train(self, runner) -> None:  # type: ignore[override]
        """Initialize progress bar before training starts."""
        if not self._enabled:
            return
            
        # Create rich progress bar with professional columns
        self.progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(complete_style="green", finished_style="bold green"),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TextColumn("•"),
            TimeElapsedColumn(),
            TextColumn("•"),
            TimeRemainingColumn(),
            console=self.console,
            transient=False,  # Keep progress bar visible
        )
        self.progress.start()

    def before_train_epoch(self, runner) -> None:  # type: ignore[override]
        """Create new progress bar for each epoch."""
        if not self._enabled or self.progress is None:
            return
            
        epoch = runner.epoch
        max_iters = len(runner.train_dataloader)
        
        description = f"Epoch {epoch + 1}/{runner.max_epochs}"
        
        self.train_task_id = self.progress.add_task(
            description,
            total=max_iters,
        )

    def after_train_iter(
        self,
        runner,  # type: ignore
        batch_idx: int,
        data_batch: dict | None = None,
        outputs: dict | None = None,
    ) -> None:
        """Update progress bar after each iteration."""
        if not self._enabled or self.progress is None or self.train_task_id is None:
            return
            
        # Build status message
        status_parts = []
        
        if self.show_loss and outputs and "loss" in outputs:
            loss = outputs["loss"]
            if hasattr(loss, "item"):
                loss = loss.item()
            status_parts.append(f"loss: {loss:.4f}")
        
        if self.show_lr and hasattr(runner, "optim_wrapper"):
            lr = runner.optim_wrapper.get_lr().get("lr", [0.0])[0]
            status_parts.append(f"lr: {lr:.2e}")
        
        if self.show_memory:
            try:
                import torch
                if torch.cuda.is_available():
                    memory_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
                    status_parts.append(f"mem: {memory_mb:.0f}MB")
            except Exception:
                pass
        
        status = " | ".join(status_parts) if status_parts else ""
        
        # Update progress
        self.progress.update(
            self.train_task_id,
            advance=1,
            description=f"Epoch {runner.epoch + 1}/{runner.max_epochs} - {status}",
        )

    def after_train_epoch(self, runner) -> None:  # type: ignore[override]
        """Complete progress bar after epoch."""
        if not self._enabled or self.progress is None or self.train_task_id is None:
            return
            
        self.progress.update(self.train_task_id, completed=True)
        self.train_task_id = None

    def before_val_epoch(self, runner) -> None:  # type: ignore[override]
        """Create validation progress bar."""
        if not self._enabled or self.progress is None:
            return
            
        val_dataloader = runner.val_dataloader
        if val_dataloader is None:
            return
            
        max_iters = len(val_dataloader)
        description = f"Validation (Epoch {runner.epoch + 1})"
        
        self.val_task_id = self.progress.add_task(
            description,
            total=max_iters,
        )

    def after_val_iter(
        self,
        runner,  # type: ignore
        batch_idx: int,
        data_batch: dict | None = None,
        outputs: dict | None = None,
    ) -> None:
        """Update validation progress bar."""
        if not self._enabled or self.progress is None or self.val_task_id is None:
            return
            
        self.progress.update(self.val_task_id, advance=1)

    def after_val_epoch(self, runner, metrics: Optional[dict] = None) -> None:  # type: ignore[override]
        """Complete validation progress bar and show metrics."""
        if not self._enabled or self.progress is None or self.val_task_id is None:
            return
            
        # Show key metrics
        status_parts = []
        if metrics:
            if "coco/bbox_mAP_50" in metrics:
                status_parts.append(f"mAP@50: {metrics['coco/bbox_mAP_50']:.4f}")
            if "coco/bbox_mAP" in metrics:
                status_parts.append(f"mAP: {metrics['coco/bbox_mAP']:.4f}")
        
        status = " | ".join(status_parts) if status_parts else "completed"
        
        self.progress.update(
            self.val_task_id,
            completed=True,
            description=f"Validation (Epoch {runner.epoch + 1}) - {status}",
        )
        self.val_task_id = None

    def after_train(self, runner) -> None:  # type: ignore[override]
        """Stop progress bar after training."""
        if not self._enabled or self.progress is None:
            return
            
        self.progress.stop()
        self.console.print("\n[bold green]✓ Training completed![/bold green]\n")
