"""General utility helpers."""

from __future__ import annotations

import subprocess
from typing import Iterable, Optional, Sequence


def run_command(
    command: Sequence[str],
    *,
    cwd: Optional[str] = None,
    description: Optional[str] = None,
    allow_fail: bool = False,
) -> None:
    """Execute a subprocess command with optional error handling."""

    try:
        subprocess.run(command, check=True, cwd=cwd)
    except subprocess.CalledProcessError as exc:
        label = description or "Command"
        print(f"Warning: {label} failed (exit code {exc.returncode}).")
        if not allow_fail:
            raise
