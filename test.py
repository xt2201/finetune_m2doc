"""Config-driven training entrypoint with Weights & Biases logging and Hugging Face uploads."""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from collections.abc import MutableMapping
from datetime import datetime
from pathlib import Path

from copy import deepcopy
from typing import Any, Dict, Optional, Sequence

# Fix TensorFlow/PyTorch memory allocation conflict
# Must be set BEFORE TensorFlow is imported (via EasyOCR dependency)
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

# Fix WandB package metadata bug - disable code/package logging
os.environ.setdefault("WANDB_DISABLE_CODE", "true")
os.environ.setdefault("WANDB_DISABLE_GIT", "true")

# Patch WandB to handle packages with None metadata
import importlib.metadata
_original_distributions = importlib.metadata.distributions

def _patched_distributions():
    """Filter out distributions with None metadata to prevent WandB crash."""
    for dist in _original_distributions():
        if dist.metadata is not None:
            yield dist

importlib.metadata.distributions = _patched_distributions

# Fix PyTorch 2.6+ weights_only=True issue with MMEngine checkpoints
# MMEngine checkpoints contain many NumPy types that are not in safe_globals
# Safest approach: Force weights_only=False for checkpoint loading
import torch

# Store original torch.load
_original_torch_load = torch.load

def _patched_torch_load(f, map_location=None, pickle_module=None, *, weights_only=None, **kwargs):
    """Patched torch.load that forces weights_only=False for local .pth files."""
    # For local checkpoint files, use weights_only=False to avoid NumPy type issues
    if isinstance(f, str) and f.endswith('.pth'):
        weights_only = False
    return _original_torch_load(f, map_location=map_location, pickle_module=pickle_module, 
                                weights_only=weights_only, **kwargs)

# Monkey patch torch.load
torch.load = _patched_torch_load

import numpy as np

import yaml
from mmengine.config import Config
from mmengine.runner import CheckpointLoader, Runner
from mmengine.utils import mkdir_or_exist

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SRC_ROOT = PROJECT_ROOT / "src"
if SRC_ROOT.exists() and str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

MMDET_ROOT = PROJECT_ROOT / "M2Doc" / "mmdetection"
if MMDET_ROOT.exists():
    if str(MMDET_ROOT) in sys.path:
        sys.path.remove(str(MMDET_ROOT))
    sys.path.insert(0, str(MMDET_ROOT))

# Import custom M2Doc models to register them
try:
    import mmdet.models.detectors  # noqa: F401
    from mmdet.models.detectors import dino_w_m2doc  # noqa: F401  # ensure the custom detector is registered
    from mmdet.models.detectors import mask_rcnn_w_m2doc  # noqa: F401  # ensure late-fusion Mask R-CNN variants register
    from mmdet.registry import MODELS as MMDET_MODELS
except ImportError as e:
    warnings.warn(f"Could not import mmdet.models.detectors - custom M2Doc models may not be available: {e}")

from src.training import hook  # noqa: F401  (Ensure custom hooks are registered)
from src.training.config import (
    apply_training_overrides,
    configure_huggingface,
    configure_wandb,
    ensure_classwise_metrics,
    load_yaml_config,
    update_default_hooks,
)
from src.training.checkpoint import (
    find_best_checkpoint,
    resolve_resume,
    validate_resume_checkpoint,
)

try:
    from pydantic import warnings as pydantic_warnings
except ImportError:  # pragma: no cover - fallback if pydantic missing
    pydantic_warnings = None

if pydantic_warnings is not None and hasattr(pydantic_warnings, 'UnsupportedFieldAttributeWarning'):
    warnings.filterwarnings(
        "ignore",
        category=pydantic_warnings.UnsupportedFieldAttributeWarning,
        module=r"wandb\.sdk",
    )
    warnings.filterwarnings(
        "ignore",
        category=pydantic_warnings.UnsupportedFieldAttributeWarning,
        module=r"pydantic\._internal\._generate_schema",
    )

warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    module=r"wandb\.analytics\.sentry",
)
warnings.filterwarnings(
    "ignore",
    category=ImportWarning,
    module=r"mmcv\.cnn\.bricks\.transformer",
)
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    module=r"mmcv\.cnn\.bricks\.transformer",
)

# Suppress expected checkpoint mismatch warnings during transfer learning
warnings.filterwarnings(
    "ignore",
    message=r".*do not match exactly.*",
)
warnings.filterwarnings(
    "ignore",
    message=r".*unexpected key in source state_dict.*",
)
warnings.filterwarnings(
    "ignore",
    message=r".*missing keys in source state_dict.*",
)
warnings.filterwarnings(
    "ignore",
    message=r".*size mismatch.*",
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train M2Doc with advanced logging")
    parser.add_argument(
        "--config-yaml",
        type=Path,
        default=Path("config.yml"),
        help="Path to the YAML file containing training and logging settings",
    )
    return parser.parse_args()


def _mapping_get(mapping: Any, key: str, default: Any = None) -> Any:
    if isinstance(mapping, dict):
        return mapping.get(key, default)
    if hasattr(mapping, "get"):
        return mapping.get(key, default)
    if hasattr(mapping, key):
        return getattr(mapping, key)
    return default


def _extract_dataset_classes(dataset_cfg: Dict[str, Any]) -> Sequence[str]:
    if not dataset_cfg:
        return ()
    metainfo = _mapping_get(dataset_cfg, "metainfo")
    classes = _mapping_get(metainfo or {}, "classes")
    if classes:
        return tuple(classes)
    nested_dataset = _mapping_get(dataset_cfg, "dataset")
    if nested_dataset:
        return _extract_dataset_classes(nested_dataset)
    datasets = _mapping_get(dataset_cfg, "datasets")
    if datasets:
        for sub_cfg in datasets:
            classes = _extract_dataset_classes(sub_cfg)
            if classes:
                return classes
    return ()


def _apply_dataset_paths(dataset_cfg: Dict[str, Any], split_info: Any) -> None:
    if not dataset_cfg:
        return
    datasets = _mapping_get(dataset_cfg, "datasets")
    if datasets:
        for sub_cfg in datasets:
            _apply_dataset_paths(sub_cfg, split_info)
        return
    nested_dataset = _mapping_get(dataset_cfg, "dataset")
    if nested_dataset:
        _apply_dataset_paths(nested_dataset, split_info)
        return

    dataset_cfg["ann_file"] = str(split_info.annotations)
    dataset_cfg["ann_prefix"] = str(split_info.ocr_dir)
    data_prefix = dict(_mapping_get(dataset_cfg, "data_prefix") or {})
    data_prefix["img"] = str(split_info.images_dir)
    dataset_cfg["data_prefix"] = data_prefix


def maybe_prepare_hf_dataset(
    cfg: Config,
    training_cfg: Dict[str, Any],
    hf_dataset_cfg: Optional[Dict[str, Any]],
) -> bool:
    if not hf_dataset_cfg:
        return False
    enabled = hf_dataset_cfg.get("enabled")
    if enabled is False:
        return False

    from src.data.hf_dataset_loader import (  # Lazy import to avoid heavy dependency during CLI parsing
        HFDatasetDownloadError,
        SplitArtifacts,
        ensure_hf_coco_dataset,
    )

    repo_id = hf_dataset_cfg.get("repo_id")
    if not repo_id:
        return False

    train_dataset_cfg = cfg.train_dataloader.dataset
    classes = tuple(hf_dataset_cfg.get("classes") or _extract_dataset_classes(train_dataset_cfg))
    if not classes:
        raise RuntimeError(
            "Unable to determine class names for HF dataset conversion. "
            "Please specify hf_dataset.classes in config.yml."
        )

    try:
        split_map = ensure_hf_coco_dataset(
            repo_id=repo_id,
            local_root=hf_dataset_cfg.get("local_root", "data"),
            classes=classes,
            splits=hf_dataset_cfg.get("splits"),
            hf_token=hf_dataset_cfg.get("token"),
            token_env=hf_dataset_cfg.get("token_env"),
            force_download=bool(hf_dataset_cfg.get("force_download", False)),
            show_progress=bool(hf_dataset_cfg.get("show_progress", True)),
        )
    except HFDatasetDownloadError as exc:
        raise RuntimeError(
            "Failed to materialise dataset from Hugging Face Hub. Check hf_dataset configuration and token."
        ) from exc

    train_info: Optional[SplitArtifacts] = split_map.get("train")
    val_info: Optional[SplitArtifacts] = split_map.get("val")
    test_info: Optional[SplitArtifacts] = split_map.get("test")

    # Merge train + val splits for training
    if train_info and val_info:
        # Create ConcatDataset combining train and val for training
        train_dataset_cfg = deepcopy(cfg.train_dataloader.dataset)
        val_dataset_cfg = deepcopy(cfg.train_dataloader.dataset)
        
        _apply_dataset_paths(train_dataset_cfg, train_info)
        _apply_dataset_paths(val_dataset_cfg, val_info)
        
        cfg.train_dataloader.dataset = dict(
            type="ConcatDataset",
            datasets=[train_dataset_cfg, val_dataset_cfg],
        )
        print(f"[train] Training on combined dataset: train ({train_info.num_images} images) + val ({val_info.num_images} images)")
    elif train_info:
        _apply_dataset_paths(cfg.train_dataloader.dataset, train_info)
        print(f"[train] Training on train split only ({train_info.num_images} images)")

    # Use test split for validation during training
    if cfg.get("val_dataloader") and test_info:
        _apply_dataset_paths(cfg.val_dataloader.dataset, test_info)
        print(f"[train] Validation on test split ({test_info.num_images} images)")
    if cfg.get("val_evaluator") and test_info:
        cfg.val_evaluator["ann_file"] = str(test_info.annotations)

    # Keep test_dataloader pointing to test split (for future testing)
    if cfg.get("test_dataloader") and test_info:
        _apply_dataset_paths(cfg.test_dataloader.dataset, test_info)
    if cfg.get("test_evaluator") and test_info:
        cfg.test_evaluator["ann_file"] = str(test_info.annotations)

    prepared_summaries = [
        f"{split} ({artefact.num_images} images)"
        for split, artefact in split_map.items()
        if artefact is not None
    ]
    if prepared_summaries:
        print("[train] Hugging Face dataset prepared: " + ", ".join(prepared_summaries))

    # Disable legacy DocLayNet augmentation when HF dataset is in use
    training_cfg["use_doclaynet"] = False
    return True


def maybe_enable_doclaynet_dataset(
    cfg: Config,
    training_cfg: Dict[str, Any],
    doclaynet_cfg: Optional[Dict[str, Any]],
    ocr_cfg: Optional[Dict[str, Any]],
) -> None:
    if not bool(training_cfg.get("use_doclaynet", False)):
        return

    options: Dict[str, Any] = doclaynet_cfg or {}

    try:
        from src.data.doclaynet_preprocessor import PreparedSplitInfo, prepare_doclaynet_dataset
    except ImportError as exc:  # pragma: no cover - missing optional dependency
        raise RuntimeError(
            "DocLayNet integration requires the preprocessing module."
        ) from exc

    raw_splits = options.get("splits", ["train"])
    if isinstance(raw_splits, str):
        splits = [raw_splits]
    else:
        splits = list(raw_splits)

    prepared_splits: Dict[str, PreparedSplitInfo] = prepare_doclaynet_dataset(
        dataset_name=options.get("dataset_name", "pierreguillou/DocLayNet-base"),
        output_root=options.get("output_root", "data/doclaynet_hf"),
        splits=splits,
        cache_dir=options.get("cache_dir"),
        force=bool(options.get("force", False)),
        skip_ocr=bool(options.get("skip_ocr", False)),
        ocr_config=ocr_cfg,
    )

    requested_split = options.get("train_split", "train")
    normalised_split = "val" if requested_split == "validation" else requested_split
    split_info = prepared_splits.get(normalised_split)
    if split_info is None:
        available = ", ".join(sorted(prepared_splits.keys())) or "none"
        raise RuntimeError(
            f"DocLayNet split '{requested_split}' is unavailable. Prepared splits: {available}."
        )

    base_dataset_cfg = getattr(cfg.train_dataloader, "dataset", None)
    if base_dataset_cfg is None:
        raise RuntimeError("The training config does not define `train_dataloader.dataset`.")

    # Merge DocLayNet into training dataset only
    # Validation and test datasets remain unchanged (using original dataset only)
    original_dataset_cfg = deepcopy(base_dataset_cfg)
    doclaynet_dataset_cfg = deepcopy(base_dataset_cfg)
    doclaynet_dataset_cfg["ann_file"] = str(split_info.ann_file)
    doclaynet_dataset_cfg["ann_prefix"] = str(split_info.ann_prefix)
    doclaynet_dataset_cfg["data_prefix"] = dict(doclaynet_dataset_cfg.get("data_prefix", {}))
    doclaynet_dataset_cfg["data_prefix"]["img"] = str(split_info.data_prefix)

    # Only modify train_dataloader, val/test dataloaders are untouched
    cfg.train_dataloader.dataset = dict(
        type="ConcatDataset",
        datasets=[original_dataset_cfg, doclaynet_dataset_cfg],
    )

    print(
        "[train] Added DocLayNet split "
        f"'{normalised_split}' (images={split_info.num_images}, annotations={split_info.num_annotations}) "
        "to training dataset (validation/test datasets remain unchanged)."
    )





def main() -> None:
    args = parse_args()
    overrides = load_yaml_config(args.config_yaml)
    training_cfg = overrides.get("training", {})

    model_cfg_path = Path(training_cfg.get(
        "model_config",
        "M2Doc/mmdetection/m2doc_config/dino-4scale_w_m2doc_r50_vi_10class.py",
    ))
    cfg = Config.fromfile(str(model_cfg_path))
    
    # Ensure custom M2Doc models are imported and registered
    if not hasattr(cfg, 'custom_imports') or cfg.custom_imports is None:
        cfg.custom_imports = dict(imports=['mmdet.models.detectors'], allow_failed_imports=False)
    
    wandb_cfg = overrides.get("wandb", {})
    hf_cfg = overrides.get("huggingface", {})

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = training_cfg.get("run_name") or f"m2doc_{timestamp}"

    wandb_enabled = configure_wandb(cfg, wandb_cfg, run_name)
    hf_enabled = configure_huggingface(hf_cfg)

    work_dir = Path(training_cfg.get("work_dir", cfg.get("work_dir", "work_dirs/m2doc_finetune")))
    cfg.work_dir = str(work_dir)
    mkdir_or_exist(work_dir)

    cfg.setdefault("randomness", {})
    seed = int(training_cfg.get("seed", 42))
    cfg.randomness.update(dict(seed=seed, deterministic=False, diff_rank_seed=True))

    val_interval = training_cfg.get("val_interval")
    if val_interval is not None and "train_cfg" in cfg and isinstance(cfg.train_cfg, dict):
        cfg.train_cfg["val_interval"] = val_interval

    checkpoint_overrides = training_cfg.get("checkpoint", {}) if isinstance(training_cfg.get("checkpoint"), dict) else {}
    log_interval = int(training_cfg.get("log_interval", 50))
    update_default_hooks(cfg, log_interval, checkpoint_overrides)
    ensure_classwise_metrics(cfg)

    apply_training_overrides(cfg, training_cfg)
    hf_dataset_cfg = overrides.get("hf_dataset")
    hf_dataset_prepared = maybe_prepare_hf_dataset(cfg, training_cfg, hf_dataset_cfg if isinstance(hf_dataset_cfg, dict) else None)
    doclaynet_cfg = overrides.get("doclaynet")
    doclaynet_options = doclaynet_cfg if isinstance(doclaynet_cfg, dict) else None
    ocr_cfg = overrides.get("ocr")
    if not hf_dataset_prepared:
        maybe_enable_doclaynet_dataset(cfg, training_cfg, doclaynet_options, ocr_cfg)

    val_step_interval_cfg = training_cfg.get("val_step_interval")
    val_step_interval = int(val_step_interval_cfg) if val_step_interval_cfg else 0
    val_step_warmup = int(training_cfg.get("val_step_warmup_iters", 0) or 0)
    val_step_skip_last = bool(training_cfg.get("val_step_skip_last", True))

    viz_interval_cfg = int(training_cfg.get("viz_interval", 1))
    viz_step_interval_cfg = training_cfg.get("viz_step_interval")
    if viz_step_interval_cfg is not None:
        viz_step_interval = int(viz_step_interval_cfg)
        if val_step_interval > 0:
            ratio = viz_step_interval // val_step_interval
            viz_interval_cfg = max(1, ratio)
        else:
            viz_interval_cfg = max(1, viz_step_interval)

    resolve_resume(cfg, training_cfg, work_dir, hf_cfg)

    cfg.custom_hooks = cfg.get("custom_hooks", [])

    # Add professional progress bar
    cfg.custom_hooks.append(
        dict(
            type="RichProgressBarHook",
            show_loss=True,
            show_lr=True,
            show_memory=True,
        )
    )

    if val_step_interval > 0:
        cfg.custom_hooks.append(
            dict(
                type="StepValidationHook",
                interval=val_step_interval,
                warmup_steps=val_step_warmup,
            )
        )

    if wandb_enabled:
        cfg.custom_hooks.append(
            dict(
                type="WandbPredictionHook",
                num_samples=int(training_cfg.get("num_viz_samples", 3)),
                score_thr=float(training_cfg.get("score_thr", 0.4)),
                interval=viz_interval_cfg,
            )
        )
        
        # Add metrics table hook
        cfg.custom_hooks.append(
            dict(
                type="WandbMetricsTableHook",
                interval=1,  # Log table every validation
            )
        )

    if hf_enabled:
        # Get metric key from checkpoint config or use default
        metric_key = checkpoint_overrides.get("save_best", "coco/bbox_mAP_50")
        
        cfg.custom_hooks.append(
            dict(
                type="HuggingFaceCheckpointHook",
                repo_id=hf_cfg["repo_id"],
                metric_key=metric_key,
                folder_name=hf_cfg.get("folder", "checkpoint"),
            )
        )

    cfg.setdefault("launcher", "none")

    # Validate resume checkpoint (already resolved by resolve_resume above)
    validate_resume_checkpoint(cfg, work_dir)

    cfg.dump(work_dir / "final_config.py")

    runner = Runner.from_cfg(cfg)
    model = getattr(runner, "model", None)
    if model is not None and not hasattr(model, "cfg"):
        # Ensure hooks that rely on model.cfg (e.g. inference utilities) work during training
        model.cfg = cfg
    runner.train()


if __name__ == "__main__":
    main()
