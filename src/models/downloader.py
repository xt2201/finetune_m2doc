"""Model download utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple


def download_model(
    weights_dir: Path,
    repo_dir: Path,
    model_choice: str,
    model_registry: Dict[str, Dict[str, object]],
) -> Tuple[Optional[Path], Optional[Path]]:
    """Ensure a model checkpoint exists locally and return its paths."""

    if model_choice not in model_registry:
        print(f"Invalid model choice. Available: {list(model_registry.keys())}")
        model_choice = next(iter(model_registry.keys()), "dino_r50")
        print(f"Using default: {model_choice}")

    info = model_registry[model_choice]
    checkpoint_name = str(info.get("checkpoint", "")).strip()
    config_rel_path = info.get("config")

    if not checkpoint_name or not config_rel_path:
        print(f"Model registry entry for '{model_choice}' is incomplete. Skipping download.")
        return None, None

    weights_dir.mkdir(parents=True, exist_ok=True)
    model_path = weights_dir / checkpoint_name

    legacy_path = repo_dir / "work_dirs" / checkpoint_name
    if legacy_path.exists() and not model_path.exists():
        print("Moving legacy checkpoint into mmdetection/work_dirs ...")
        model_path.parent.mkdir(parents=True, exist_ok=True)
        legacy_path.rename(model_path)

    if not model_path.exists():
        source = info.get("source", {}) if isinstance(info, dict) else {}
        source_type = None
        source_id = None
        if isinstance(source, dict):
            source_type = source.get("type")
            source_id = source.get("id")

        if source_type == "gdrive" and source_id:
            print(f"\nDownloading {model_choice} model from Google Drive...")
            print("This may take a few minutes...")

            try:
                import gdown  # type: ignore

                url = f"https://drive.google.com/uc?id={source_id}"
                gdown.download(url, str(model_path), quiet=False)
                print(f"Model downloaded successfully to {model_path}")
            except Exception as exc:  # pragma: no cover - network dependent
                print(f"Error downloading model: {exc}")
                print("\nAlternative: Download manually from:")
                print(f"https://drive.google.com/file/d/{source_id}/view")
                print(f"Save it as: {model_path}")
                return None, None
        else:
            print(f"No download source configured for model '{model_choice}'.")
            print(f"Expected checkpoint at: {model_path}")
            return None, None
    else:
        print(f"Model already exists at {model_path}")

    config_path = repo_dir / str(config_rel_path)
    return model_path, config_path
