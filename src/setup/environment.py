"""Environment preparation helpers."""

from __future__ import annotations

import sys
from typing import Optional

from ..core.paths import ProjectPaths
from ..core.utils import run_command


def setup_environment(paths: ProjectPaths) -> None:
    """Ensure the repository, dependencies, and search paths are ready."""

    print("Setting up M2Doc environment...")

    if not paths.repo_dir.exists():
        print("Cloning M2Doc repository...")
        run_command(
            ["git", "clone", "https://github.com/johnning2333/M2Doc.git"],
            cwd=str(paths.base_dir),
            description="Clone M2Doc repository",
        )
        print("Repository cloned successfully!")
    else:
        print("M2Doc repository already present; skipping clone.")

    if paths.requirements_file.exists():
        print("\nInstalling dependencies from requirements.txt ...")
        run_command(
            [sys.executable, "-m", "pip", "install", "-U", "-r", str(paths.requirements_file)],
            description="Install base dependencies",
        )
    else:
        print(f"\nWarning: requirements file not found at {paths.requirements_file}.")

    if paths.mmdet_requirements.exists():
        print("\nAligning MMDetection runtime dependencies...")
        run_command(
            [sys.executable, "-m", "pip", "install", "-U", "-r", str(paths.mmdet_requirements)],
            description="Install MMDetection runtime dependencies",
        )
    else:
        print("\nWarning: MMDetection requirements file not found; skipping mmcv/mmengine installation.")

    _ensure_python_path(paths.mmdet_dir)
    _log_versions()
    print("Setup complete!")


def _ensure_python_path(mmdet_dir) -> None:
    """Add MMDetection to the Python path if necessary."""

    try:
        import mmdet  # type: ignore
        print(f"\nMMDetection already installed (version: {mmdet.__version__})")
        return
    except ImportError:
        pass

    if mmdet_dir.exists():
        print("\nAdding MMDetection to Python path...")
        sys.path.insert(0, str(mmdet_dir))
        try:
            import mmdet  # type: ignore
            print(f"MMDetection loaded from source (version: {mmdet.__version__})")
        except ImportError as exc:  # pragma: no cover - diagnostics only
            print(f"Warning: Could not import mmdet even after adding to path: {exc}")
    else:
        print("\nWarning: mmdetection directory missing; cannot load package.")


def _log_versions() -> None:
    try:
        import mmcv  # type: ignore
        print(f"mmcv version in use: {mmcv.__version__}")
    except ImportError:
        print("\nWarning: mmcv import failed; inference may not run.")
