"""Step-based validation hook."""
from __future__ import annotations

from mmengine.hooks import Hook

from mmdet.registry import HOOKS


@HOOKS.register_module()
class StepValidationHook(Hook):
    """Trigger validation every N iterations instead of every epoch.
    
    This allows running validation more frequently on large datasets
    without waiting for epoch boundaries.
    """

    priority = "NORMAL"

    def __init__(self, interval: int = 1000, warmup_steps: int = 0) -> None:
        self.interval = max(1, interval)
        self.warmup_steps = max(0, warmup_steps)

    def after_train_iter(
        self,
        runner,  # type: ignore
        batch_idx: int,
        data_batch: dict | None = None,
        outputs: dict | None = None,
    ) -> None:
        """Check if validation should run after this iteration."""
        current_iter = runner.iter
        
        # Skip during warmup phase
        if current_iter < self.warmup_steps:
            return
        
        # Skip iter 0 to avoid running validation before any training
        # (can happen when resuming from checkpoint at epoch boundary)
        if current_iter == 0:
            return
        
        # Check if we should run validation at this step
        if current_iter % self.interval == 0:
            # Store current iteration for step-aware hooks
            runner.message_hub.update_info("step_val_iter", current_iter)
            
            # Trigger validation
            runner.val_loop.run()
