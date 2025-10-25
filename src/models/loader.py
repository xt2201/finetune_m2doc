"""Model loading utilities."""

from __future__ import annotations

import sys
from pathlib import Path


def load_mmdet_model(config_path: Path, checkpoint_path: Path, device: str = "cuda"):
    """Load an MMDetection model with patched torch.load behaviour."""

    print(f"\nLoading model from {checkpoint_path}...")

    # Ensure M2Doc/mmdetection is in sys.path for custom models
    loader_root = Path(__file__).resolve().parent.parent.parent
    mmdet_root = loader_root / "M2Doc" / "mmdetection"
    
    if mmdet_root.exists():
        # Insert at beginning to override any installed mmdet
        if str(mmdet_root) in sys.path:
            sys.path.remove(str(mmdet_root))
        sys.path.insert(0, str(mmdet_root))

    original_load = None
    try:
        import torch

        # Register custom M2Doc models before initializing detector
        try:
            import mmdet.models.detectors  # noqa: F401
            # Import custom M2Doc detector modules explicitly
            from mmdet.models.detectors import dino_w_m2doc  # noqa: F401
            from mmdet.models.detectors import mask_rcnn_w_m2doc  # noqa: F401
        except ImportError as exc:
            print(f"Warning: Could not import custom M2Doc models: {exc}")

        original_load = torch.load
        def patched_load(*args, **kwargs):
            kwargs["weights_only"] = False
            return original_load(*args, **kwargs)

        torch.load = patched_load

        from mmdet.apis import init_detector  # type: ignore

        model = init_detector(str(config_path), str(checkpoint_path), device=device)
        print("Model loaded successfully!")
        return model
    except ImportError as exc:
        print(f"Error importing mmdet: {exc}")
        print("Please make sure MMDetection is properly installed.")
        return None
    except Exception as exc:
        print(f"Error loading model: {exc}")
        return None
    finally:
        if original_load is not None:
            try:
                import torch

                torch.load = original_load
            except Exception:
                pass
