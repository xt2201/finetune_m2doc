"""High-level orchestration for the inference workflow."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional
import sys

from ..setup.environment import setup_environment
from .detector import run_inference
from ..ocr_compat import extract_text_bboxes
from ..models import download_model, load_mmdet_model
from ..core.paths import ProjectPaths
from ..visualization import visualize_results


@dataclass
class InferenceConfig:
    model_choice: str
    confidence_threshold: float
    use_gpu: bool
    languages: tuple[str, ...]
    models: Dict[str, Dict[str, object]]
    output_path: Path
    quick_test_model: str
    quick_test_image: Path
    quick_test_output: Path

    @classmethod
    def from_config(
        cls,
        *,
        settings: Dict[str, object],
        base_dir: Path,
        model_choice: str,
        confidence_threshold: float,
        use_gpu: bool,
    ) -> "InferenceConfig":
        languages_cfg = settings.get("languages", ["en", "vi"])
        languages = tuple(str(lang) for lang in languages_cfg) if isinstance(languages_cfg, (list, tuple)) else ("en", "vi")

        models_cfg = settings.get("models", {})
        if not isinstance(models_cfg, dict) or not models_cfg:
            raise ValueError("Inference configuration must define at least one model under 'models'.")
        models_cfg = {str(key): value for key, value in models_cfg.items() if isinstance(value, dict)}
        if not models_cfg:
            raise ValueError("No valid model entries found in inference configuration.")

        output_rel = settings.get("output_path", "output_visualization.png")
        output_path = Path(output_rel)
        if not output_path.is_absolute():
            output_path = base_dir / output_path

        quick_cfg = settings.get("quick_test", {})
        quick_model = str(quick_cfg.get("model", model_choice))
        quick_image = Path(quick_cfg.get("image", "demo/m2doc.png"))
        if not quick_image.is_absolute():
            quick_image = base_dir / quick_image

        quick_output = Path(quick_cfg.get("output_path", "demo_output.png"))
        if not quick_output.is_absolute():
            quick_output = base_dir / quick_output

        return cls(
            model_choice=model_choice,
            confidence_threshold=confidence_threshold,
            use_gpu=use_gpu,
            languages=languages,
            models=models_cfg,
            output_path=output_path,
            quick_test_model=quick_model,
            quick_test_image=quick_image,
            quick_test_output=quick_output,
        )

    @property
    def device(self) -> str:
        if self.use_gpu:
            try:
                import torch

                return "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                return "cpu"
        return "cpu"


def run_standard_pipeline(paths: ProjectPaths, config: InferenceConfig) -> None:
    device = config.device
    _print_header(device, config)

    setup_environment(paths)

    model_path, config_path = download_model(
        paths.weights_dir,
        paths.repo_dir,
        config.model_choice,
        config.models,
    )
    if model_path is None or config_path is None:
        print("\nError: Could not download model. Please download manually.")
        return

    image_path = _locate_image(paths)
    if image_path is None:
        return

    model = load_mmdet_model(config_path, model_path, device)
    if model is None:
        print("\nError: Could not load model.")
        return

    ocr_callable = lambda path: extract_text_bboxes(
        path,
        languages=config.languages,
        use_gpu=config.use_gpu,
    )
    boxes, scores, labels = run_inference(
        model,
        image_path,
        device=device,
        ocr_callable=ocr_callable,
    )

    output_path = config.output_path
    visualize_results(
        image_path,
        boxes,
        scores,
        labels,
        threshold=config.confidence_threshold,
        output_path=output_path,
    )

    print("\n" + "=" * 60)
    print("✓ Inference completed successfully!")
    print("=" * 60)


def run_quick_test(paths: ProjectPaths, config: InferenceConfig) -> None:
    device = config.device
    print("=" * 60)
    print("Quick Test Mode - Using Demo Image")
    print("=" * 60)

    demo_image = config.quick_test_image
    if not demo_image.exists():
        print(f"Demo image not found: {demo_image}")
        return

    print(f"Demo image: {demo_image}")

    model_path, config_path = download_model(
        paths.weights_dir,
        paths.repo_dir,
        config.quick_test_model,
        config.models,
    )
    if model_path is None or config_path is None:
        print("Failed to prepare model for quick test.")
        return

    if str(paths.mmdet_dir) not in sys.path:
        sys.path.insert(0, str(paths.mmdet_dir))

    model = load_mmdet_model(config_path, model_path, device)
    if model is None:
        print("Failed to load model")
        return

    ocr_callable = lambda path: extract_text_bboxes(
        path,
        languages=config.languages,
        use_gpu=config.use_gpu,
    )
    boxes, scores, labels = run_inference(
        model,
        demo_image,
        device=device,
        ocr_callable=ocr_callable,
    )

    output_path = config.quick_test_output
    visualize_results(
        demo_image,
        boxes,
        scores,
        labels,
        threshold=config.confidence_threshold,
        output_path=output_path,
    )

    print(f"\nOutput saved to: {output_path}")
    print("✓ Quick test completed!")


def _locate_image(paths: ProjectPaths) -> Optional[Path]:
    image_path = paths.base_dir / "data_infer/data.png"
    if image_path.exists():
        print(f"\nUsing image: {image_path.resolve()}")
        return image_path

    search_paths = [
        paths.base_dir / "data_infer/data.png",
        paths.repo_dir / "data_infer/data.png",
        paths.base_dir.parent / "data_infer/data.png",
    ]

    for candidate in search_paths:
        if candidate.exists():
            print(f"\nUsing image: {candidate.resolve()}")
            return candidate

    print("\nError: Image file not found!")
    print("Please place 'data_infer/data.png' in one of these locations:")
    for candidate in search_paths:
        print(f"  - {candidate.resolve()}")
    return None


def _print_header(device: str, config: InferenceConfig) -> None:
    print("=" * 60)
    print("M2Doc Document Layout Analysis - Inference Script")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Model: {config.model_choice}")
    print(f"Confidence threshold: {config.confidence_threshold}")
    print("=" * 60)
