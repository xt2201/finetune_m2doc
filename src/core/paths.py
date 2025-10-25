"""Project path utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved filesystem locations used by the inference pipeline."""

    base_dir: Path
    repo_dir: Path
    mmdet_dir: Path
    requirements_file: Path
    mmdet_requirements: Path
    weights_dir: Path

    @classmethod
    def from_base(cls, base_dir: Path) -> "ProjectPaths":
        repo_dir = base_dir / "M2Doc"
        mmdet_dir = repo_dir / "mmdetection"
        return cls(
            base_dir=base_dir,
            repo_dir=repo_dir,
            mmdet_dir=mmdet_dir,
            requirements_file=base_dir / "requirements.txt",
            mmdet_requirements=mmdet_dir / "requirements" / "mminstall.txt",
            weights_dir=mmdet_dir / "work_dirs",
        )
