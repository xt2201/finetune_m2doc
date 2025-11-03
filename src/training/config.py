"""Training configuration management utilities.

This module handles all configuration-related operations for training:
- YAML configuration loading
- WandB integration setup
- HuggingFace Hub configuration
- Training parameter overrides
- Config validation and updates
"""
from __future__ import annotations

import os
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from mmengine.config import Config


def load_yaml_config(path: Path) -> Dict[str, Any]:
    """Load YAML configuration file.
    
    Args:
        path: Path to YAML configuration file
        
    Returns:
        Dictionary containing configuration, empty dict if file doesn't exist
    """
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def configure_wandb(cfg: Config, wandb_cfg: Dict[str, Any], run_name: str) -> bool:
    """Configure Weights & Biases logging backend.
    
    Args:
        cfg: MMEngine configuration object
        wandb_cfg: WandB configuration dictionary
        run_name: Name for the training run
        
    Returns:
        True if WandB was enabled, False otherwise
    """
    enabled = bool(wandb_cfg.get("enabled", False))
    if not enabled:
        return False

    api_key = wandb_cfg.get("api_key")
    api_key_env = wandb_cfg.get("api_key_env")
    if not api_key and api_key_env:
        api_key = os.getenv(api_key_env)
    if api_key:
        os.environ.setdefault("WANDB_API_KEY", api_key)

    try:
        import wandb  # type: ignore

        login_key = os.getenv("WANDB_API_KEY")
        if login_key:
            wandb.login(key=login_key)
    except Exception:  # pylint: disable=broad-except
        pass

    vis_backends = cfg.visualizer.get("vis_backends", []) if cfg.get("visualizer", None) else []
    vis_backends = [backend for backend in vis_backends if backend.get("type") != "WandbVisBackend"]
    vis_backends.append(
        {
            "type": "WandbVisBackend",
            "init_kwargs": {
                "project": wandb_cfg.get("project", "m2doc"),
                "name": run_name,
            },
        }
    )

    if cfg.get("visualizer", None):
        cfg.visualizer["vis_backends"] = vis_backends
    else:
        cfg.visualizer = {
            "type": "DetLocalVisualizer",
            "vis_backends": vis_backends,
            "name": "visualizer",
        }
    return True


def configure_huggingface(hf_cfg: Dict[str, Any]) -> bool:
    """Configure HuggingFace Hub integration.
    
    Args:
        hf_cfg: HuggingFace configuration dictionary
        
    Returns:
        True if HuggingFace was enabled, False otherwise
    """
    if not hf_cfg or hf_cfg.get("enabled") is False:
        return False
    api_key = hf_cfg.get("api_key")
    api_key_env = hf_cfg.get("api_key_env")
    if not api_key and api_key_env:
        api_key = os.getenv(api_key_env)
    if not api_key:
        api_key = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
    if api_key:
        os.environ.setdefault("HF_TOKEN", api_key)
    return bool(hf_cfg.get("repo_id"))


def update_default_hooks(cfg: Config, log_interval: int, checkpoint_overrides: Dict[str, Any]) -> None:
    """Update default training hooks configuration.
    
    Args:
        cfg: MMEngine configuration object
        log_interval: Logging interval in iterations
        checkpoint_overrides: Checkpoint hook configuration overrides
    """
    cfg.setdefault("default_hooks", {})
    cfg.default_hooks.setdefault("logger", {})
    
    # Configure logger hook for WandB metric logging
    # Keep it enabled but reduce verbosity by increasing interval
    cfg.default_hooks["logger"] = dict(
        type="LoggerHook",
        interval=log_interval,
        log_metric_by_epoch=True,
        ignore_last=False,
    )
    
    # Add rich progress bar hook for better visualization
    cfg.default_hooks.setdefault("timer", dict(type="IterTimerHook"))
    
    # Runtime info hook for system stats
    cfg.default_hooks.setdefault("runtime_info", dict(type="RuntimeInfoHook"))

    checkpoint_cfg = dict(
        type="CheckpointHook",
        interval=checkpoint_overrides.get("interval", 1),
        by_epoch=True,
        save_best=checkpoint_overrides.get("save_best", "coco/bbox_mAP_50"),
        rule=checkpoint_overrides.get("rule", "greater"),
        max_keep_ckpts=checkpoint_overrides.get("max_keep_ckpts", 3),
    )
    if "filename_tmpl" in checkpoint_overrides:
        checkpoint_cfg["filename_tmpl"] = checkpoint_overrides["filename_tmpl"]
    cfg.default_hooks["checkpoint"] = checkpoint_cfg


def ensure_classwise_metrics(cfg: Config) -> None:
    """Enable per-class metrics in evaluators.
    
    Args:
        cfg: MMEngine configuration object
    """
    for key in ("val_evaluator", "test_evaluator"):
        evaluator = cfg.get(key)
        if evaluator is None:
            continue
        evaluator["metric"] = ["bbox"]
        evaluator["classwise"] = True
        evaluator.setdefault("format_only", False)
        evaluator.setdefault("backend_args", None)


def deep_update(target: MutableMapping[str, Any], updates: Dict[str, Any]) -> MutableMapping[str, Any]:
    """Recursively update nested dictionary.
    
    Args:
        target: Target dictionary to update
        updates: Updates to apply
        
    Returns:
        Updated target dictionary
    """
    for key, value in updates.items():
        if key in target and isinstance(target[key], MutableMapping) and isinstance(value, dict):
            deep_update(target[key], value)
        else:
            target[key] = value
    return target


def apply_dict_override(cfg: Config, key: str, override: Dict[str, Any]) -> None:
    """Apply dictionary override to config key.
    
    Args:
        cfg: MMEngine configuration object
        key: Configuration key to override
        override: Override values
    """
    if not override:
        return
    current = cfg.get(key, None)
    if isinstance(current, MutableMapping):
        deep_update(current, override)
    else:
        cfg[key] = override


def apply_training_overrides(cfg: Config, training_cfg: Dict[str, Any]) -> None:
    """Apply training configuration overrides.
    
    Args:
        cfg: MMEngine configuration object
        training_cfg: Training configuration dictionary with overrides
    """
    for dataloader_key in ("train_dataloader", "val_dataloader", "test_dataloader"):
        override = training_cfg.get(dataloader_key)
        if isinstance(override, dict):
            apply_dict_override(cfg, dataloader_key, override)

    optim_override = training_cfg.get("optim_wrapper")
    if isinstance(optim_override, dict):
        apply_dict_override(cfg, "optim_wrapper", optim_override)

    auto_scale_override = training_cfg.get("auto_scale_lr")
    if isinstance(auto_scale_override, dict):
        apply_dict_override(cfg, "auto_scale_lr", auto_scale_override)

    train_cfg_override = training_cfg.get("train_cfg")
    if isinstance(train_cfg_override, dict):
        existing_train_cfg = cfg.get("train_cfg")
        if isinstance(existing_train_cfg, MutableMapping):
            deep_update(existing_train_cfg, train_cfg_override)
        else:
            cfg.train_cfg = train_cfg_override

    param_scheduler_override = training_cfg.get("param_scheduler")
    if param_scheduler_override is not None:
        cfg.param_scheduler = param_scheduler_override

    max_epochs = training_cfg.get("max_epochs")
    if max_epochs is not None:
        cfg.max_epochs = int(max_epochs)
        train_cfg = cfg.get("train_cfg")
        if isinstance(train_cfg, MutableMapping):
            train_cfg["max_epochs"] = int(max_epochs)


def get_max_epochs(cfg: Config) -> Optional[int]:
    """Extract maximum training epochs from config.
    
    Args:
        cfg: MMEngine configuration object
        
    Returns:
        Maximum epochs or None if not configured
    """
    train_cfg = cfg.get("train_cfg")
    if isinstance(train_cfg, MutableMapping) and train_cfg.get("max_epochs") is not None:
        return int(train_cfg["max_epochs"])
    max_epochs = cfg.get("max_epochs")
    if max_epochs is not None:
        return int(max_epochs)
    return None
