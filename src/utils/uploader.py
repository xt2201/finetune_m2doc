"""Secure file upload utilities for HuggingFace Hub.

This module provides secure file upload functionality with proper
environment variable handling and error reporting.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

from huggingface_hub import HfApi


def upload_to_huggingface(
    file_path: str | Path,
    repo_id: str,
    *,
    path_in_repo: Optional[str] = None,
    repo_type: str = "model",
    revision: str = "main",
    token: Optional[str] = None,
    commit_message: Optional[str] = None,
) -> str:
    """Upload a file to HuggingFace Hub with progress tracking.
    
    Args:
        file_path: Local path to file to upload
        repo_id: HuggingFace repository ID (format: username/repo-name)
        path_in_repo: Path in repository (defaults to filename)
        repo_type: Type of repository ('model', 'dataset', or 'space')
        revision: Git revision (branch name, default: 'main')
        token: HuggingFace API token (defaults to HF_TOKEN env var)
        commit_message: Custom commit message
        
    Returns:
        Commit URL on success
        
    Raises:
        FileNotFoundError: If local file doesn't exist
        ValueError: If authentication token is missing
        RuntimeError: If upload fails
        
    Example:
        >>> # Set token via environment variable
        >>> os.environ['HF_TOKEN'] = 'hf_...'
        >>> 
        >>> # Upload file
        >>> url = upload_to_huggingface(
        ...     'model.pth',
        ...     'username/my-model',
        ...     commit_message='Add trained model'
        ... )
    """
    file_path = Path(file_path)
    
    # Validate file exists
    if not file_path.exists():
        raise FileNotFoundError(
            f"File not found: {file_path}\\n"
            f"Please check the file path and try again."
        )
    
    # Get authentication token
    if token is None:
        token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    
    if not token:
        raise ValueError(
            "HuggingFace API token not provided.\\n"
            "Please set HF_TOKEN environment variable or pass token parameter.\\n"
            "You can get your token from: https://huggingface.co/settings/tokens\\n"
            "\\n"
            "Set it via:\\n"
            "  export HF_TOKEN='hf_...'\\n"
            "Or authenticate via CLI:\\n"
            "  huggingface-cli login"
        )
    
    # Calculate file size
    file_size_bytes = file_path.stat().st_size
    file_size_gb = file_size_bytes / (1024**3)
    
    print(f"📁 File: {file_path}")
    print(f"📦 Size: {file_size_gb:.2f} GB ({file_size_bytes:,} bytes)")
    print(f"🎯 Uploading to: {repo_id}")
    
    # Initialize HuggingFace API
    api = HfApi(token=token)
    
    # Determine path in repo
    if path_in_repo is None:
        path_in_repo = file_path.name
    
    # Generate commit message
    if commit_message is None:
        commit_message = f"Upload {path_in_repo} ({file_size_gb:.2f} GB)"
    
    print(f"\\n⏳ Starting upload...")
    start_time = time.time()
    
    try:
        # Upload file
        commit_url = api.upload_file(
            path_or_fileobj=str(file_path),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type=repo_type,
            revision=revision,
            commit_message=commit_message,
        )
        
        # Calculate upload stats
        end_time = time.time()
        upload_duration = end_time - start_time
        upload_speed_mbps = (file_size_gb * 8 * 1024) / upload_duration if upload_duration > 0 else 0
        
        print("\\n✅ UPLOAD SUCCESSFUL!")
        print(f"⏱️  Duration: {upload_duration:.2f} seconds")
        print(f"🚀 Speed: {upload_speed_mbps:.2f} Mbps")
        print(f"🔗 Commit: {commit_url}")
        
        return commit_url
        
    except Exception as e:
        print("\\n❌ UPLOAD FAILED")
        print(f"Error: {e}")
        raise RuntimeError(f"Failed to upload file to HuggingFace: {e}") from e


def main() -> None:
    """Command-line interface for file upload."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Upload files to HuggingFace Hub",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Upload model checkpoint
  python -m src.utils.uploader model.pth username/my-model
  
  # Upload with custom path in repo
  python -m src.utils.uploader model.pth username/my-model --path checkpoints/model.pth
  
  # Upload to dataset repository
  python -m src.utils.uploader data.csv username/my-dataset --repo-type dataset

Environment Variables:
  HF_TOKEN              HuggingFace API token (required if not logged in)
  HUGGINGFACEHUB_API_TOKEN  Alternative token variable name
        """,
    )
    
    parser.add_argument(
        "file_path",
        help="Local file path to upload",
    )
    parser.add_argument(
        "repo_id",
        help="HuggingFace repository ID (format: username/repo-name)",
    )
    parser.add_argument(
        "--path-in-repo",
        help="Path in repository (defaults to filename)",
    )
    parser.add_argument(
        "--repo-type",
        choices=["model", "dataset", "space"],
        default="model",
        help="Repository type (default: model)",
    )
    parser.add_argument(
        "--revision",
        default="main",
        help="Git revision/branch (default: main)",
    )
    parser.add_argument(
        "--token",
        help="HuggingFace API token (defaults to HF_TOKEN env var)",
    )
    parser.add_argument(
        "--message",
        help="Commit message",
    )
    
    args = parser.parse_args()
    
    try:
        upload_to_huggingface(
            file_path=args.file_path,
            repo_id=args.repo_id,
            path_in_repo=args.path_in_repo,
            repo_type=args.repo_type,
            revision=args.revision,
            token=args.token,
            commit_message=args.message,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"\\nError: {e}")
        raise SystemExit(1) from e


if __name__ == "__main__":
    main()
