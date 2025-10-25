# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added
- **New `infer.py` script** with HuggingFace checkpoint auto-download
  - Support for positional image argument
  - `--local-checkpoint` and `--local-config` options for finetuned models
  - `--threshold` option for confidence adjustment
  - `--output` option for custom output paths
  
- **Checkpoint inspection tool** (`src/training/checkpoint_info.py`)
  - Display training progress (epoch, iteration)
  - Show best score and checkpoint path
  - List all validation metrics (mAP, class-wise precision)
  - Verbose mode for detailed metrics
  
- **Modular source code architecture** in `src/` directory
  - `src/cli/`: Command-line parsing utilities
  - `src/training/`: Training configuration and checkpoint management
  - `src/training/hooks/`: Modular training hooks (4 separate files)
  - `src/inference/`: Inference pipeline
  - `src/models/`: Model loading and downloading
  - `src/ocr/`: OCR engine factory and implementations
  - `src/visualization/`: Result visualization
  - `src/utils/`: Utilities including secure HuggingFace uploader
  
- **Label mapping fix** for M2Doc 10-class models
  - Separate mappings for DocLayNet (11 classes) and M2Doc (10 classes)
  - Default to M2Doc mapping for finetuned models
  
- **Setup script** (`setup_mmdet.sh`) for MMDetection installation
  - Automatic detection of M2Doc directory
  - Python path configuration via .pth file
  - Installation verification
  
- **Cache cleaning script** (`clean_cache.sh`)
  - Removes all `__pycache__` directories
  - Deletes `.pyc` and `.pyo` files
  - Helpful after refactoring to avoid import errors
  
- **Comprehensive documentation**
  - Updated README with project structure
  - New INSTALLATION.md with detailed setup guide
  - New CHECKPOINT_INFO.md for checkpoint tool
  - Configuration examples in README
- **Streaming data pipeline**
  - `src/data/hf_dataset_loader.py` streams datasets from the Hugging Face Hub into COCO format
  - `tools/upload_hf_dataset.py` publishes local datasets to the Hub for sharing
  - `config.example.yml` provides a secret-free template configuration

### Changed
- **Refactored `train.py`** (301 lines, down from 655)
  - Extracted configuration management to `src/training/config.py`
  - Extracted checkpoint operations to `src/training/checkpoint.py`
  - Fixed duplicate resume logic
  - Fixed missing imports
  - Fixed hook parameter issues
  
- **Refactored `app.py`** (60 lines, down from 135)
  - Uses new CLI parsing utilities from `src/cli/`
  - Cleaner code structure
  
- **Refactored training hooks** (4 separate files from 1 monolithic file)
  - `src/training/hooks/wandb_prediction.py` (115 lines)
  - `src/training/hooks/huggingface_checkpoint.py` (200 lines)
  - `src/training/hooks/step_validation.py` (50 lines)
  - `src/training/hooks/wandb_metrics.py` (120 lines)
  
- **Updated `upload.py`** with security improvements
  - Uses environment variables instead of hardcoded API key
  - Redirects to `src.utils.uploader` for implementation
  
- **Updated `requirements.txt`**
  - Removed `mmdet` (installed via setup script)
  - Added note about manual MMDetection installation
  
- **Updated visualization** (`src/visualization/drawer.py`)
  - Fixed label mapping for both 10-class and 11-class models
  - Better default label mapping selection
- **Training workflow updates**
  - `train.py` now streams datasets via `hf_dataset` configuration and disables DocLayNet augmentation automatically
  - Hugging Face checkpoints are auto-resumed when available and uploaded back during training
- **Configuration defaults**
  - `config.yml` sanitised to rely on environment variables for secrets
  - Added `config.example.yml` for easy customisation
  - README refreshed with zero-setup quick start and dataset publishing guide

### Fixed
- **Class mismatch bug** when loading finetuned checkpoints
  - Added `--local-config` option to specify matching config
  - Clear error messages for config mismatches
  
- **Label mapping bug** showing wrong class names
  - Table detected but displayed as "List-item"
  - Now correctly maps class indices to names
  
- **Best score tracking** in checkpoints
  - Added `load_checkpoint_info()` to read from `message_hub['runtime_info']`
  - Checkpoint tool now correctly displays best scores
  
- **Training resume issues**
  - Fixed duplicate resume logic in train.py
  - Fixed checkpoint validation
  
- **HuggingFace download deprecation warning**
  - Removed `local_dir_use_symlinks` parameter

### Security
- **Removed hardcoded HuggingFace API token** from `upload.py`
  - Now uses `HUGGINGFACE_TOKEN` environment variable
  - Safer for version control

## [0.1.0] - Initial Release

### Added
- Basic training pipeline with M2Doc DINO models
- Inference pipeline with OCR integration
- WandB logging integration
- Basic visualization tools
- YAML-based configuration
- DocLayNet dataset support

---

## Version History

- **Unreleased**: Major refactoring and new features (current state)
- **0.1.0**: Initial release with basic functionality
