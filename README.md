# M2Doc Document Layout Analysis

Complete training and inference pipeline for M2Doc document layout analysis with **real OCR integration**.

## Features

✅ **Training Pipeline**: Fine-tune DINO models on custom datasets with WandB logging  
✅ **Inference Pipeline**: Document layout analysis with automatic checkpoint download from HuggingFace  
✅ **Real OCR Integration**: EasyOCR text extraction (English + Vietnamese)  
✅ **Multi-modal Fusion**: Visual + text features for improved accuracy  
✅ **Checkpoint Management**: Tools to inspect training metrics and model performance  
✅ **Flexible Configuration**: YAML-based configuration with CLI overrides  
✅ **Zero Setup Datasets**: Streams training data directly from Hugging Face Hub  

## Quick Start

### Installation

```bash
pip install -U -r requirements.txt
bash setup_mmdet.sh
```

### Authenticate with Hugging Face (One-Time)

```bash
huggingface-cli login  # or export HF_TOKEN=<your_token>
```

> The token is used to stream the dataset from `xt2201/fci_doclayout` and to auto-resume checkpoints from `xt2201/finetune_m2doc`.

### Start Training

```bash
python train.py
```

That's it — the script will pull the dataset, stream it locally in COCO format, and resume from the best checkpoint on the hub if available.

📚 Need more detail? See `docs/INSTALLATION.md` (if checked out locally) for platform-specific notes, GPU setup, and troubleshooting tips.

## Usage

### 1. Training

```bash
python train.py
```

What happens automatically:
- Streams the dataset specified in `hf_dataset.repo_id` directly from the Hugging Face Hub and materialises it into the local COCO layout expected by MMDetection.
- Resumes from the best checkpoint already published to `xt2201/finetune_m2doc` when available.
- Uploads improved checkpoints back to the Hub during training (configurable in `config.yml`).

Customise hyperparameters by editing `config.yml` (or copying from `config.example.yml`). You can also point to an alternative config file:

```bash
python train.py --config-yaml my_experiment.yml
```

Create a new configuration quickly:

```bash
cp config.example.yml my_experiment.yml
```

Optional services:
- Enable Weights & Biases by setting `WANDB_API_KEY` and toggling `wandb.enabled` in the config.
- Override Hugging Face authentication by exporting `HF_TOKEN` or custom environment variables defined in the config.

### 2. Inference

#### Quick Test (Demo Image)

```bash
python infer.py --quick-test
```

Uses demo image with pretrained checkpoint from HuggingFace.

#### Inference on Custom Image

```bash
# With HuggingFace checkpoint (auto-download)
python infer.py path/to/image.png

# With local checkpoint
python infer.py path/to/image.png \
  --local-checkpoint work_dirs/m2doc_finetune/best_coco_bbox_mAP_50_epoch_0.pth \
  --local-config work_dirs/m2doc_finetune/dino-4scale_w_m2doc_r50_vi_10class.py

# With custom threshold
python infer.py path/to/image.png --threshold 0.5

# Specify output location
python infer.py path/to/image.png --output results/analyzed.png
```

**Important:** When using finetuned checkpoints, always specify `--local-config` to match the number of classes:
- **Finetuned models (10 classes)**: Use config from `work_dirs/m2doc_finetune/*.py`
- **Pretrained models (11 classes)**: Uses default DocLayNet config

### 3. Legacy Inference (app.py)

```bash
# Quick test
python app.py --quick-test

# Full inference (requires local checkpoint)
python app.py
```

## Project Structure

```
m2doc/
├── train.py                    # Training entry point
├── infer.py                    # Inference entry point (new, HuggingFace support)
├── app.py                      # Legacy inference script
├── config.yml                  # Main configuration file
├── setup_mmdet.sh             # MMDetection setup script
├── requirements.txt            # Python dependencies
│
├── src/                        # Modular source code
│   ├── cli/                   # Command-line parsing
│   ├── core/                  # Core utilities
│   ├── data/                  # Data preprocessing
│   ├── inference/             # Inference pipeline
│   ├── models/                # Model loading & downloading
│   ├── ocr/                   # OCR engines
│   ├── setup/                 # Environment setup
│   ├── training/              # Training utilities
│   │   ├── hooks/            # Custom training hooks
│   │   ├── checkpoint.py     # Checkpoint management
│   │   ├── checkpoint_info.py # Checkpoint inspection tool
│   │   └── config.py         # Configuration management
│   ├── utils/                 # Misc utilities
│   └── visualization/         # Result visualization
│
├── M2Doc/                      # M2Doc repository (submodule/clone)
│   └── mmdetection/           # Custom MMDetection with M2Doc modules
│
├── data/                       # Dataset directory
│   ├── train/                 # Training images & labels
│   ├── val/                   # Validation images & labels
│   ├── test/                  # Test images & labels
│   └── annotations/           # COCO-format annotations
│
├── work_dirs/                  # Training outputs
│   └── m2doc_finetune/
│       ├── *.pth              # Model checkpoints
│       ├── *.py               # Saved configs
│       └── 20*/               # Training logs by date
│
├── output/                     # Inference outputs
└── docs/                       # Documentation
    ├── CHECKPOINT_INFO.md     # Checkpoint tool guide
    ├── TRAINING.md            # Training guide (TODO)
    └── *.md                   # Other docs
```

## How It Works

### OCR Integration

The pipeline uses **EasyOCR** to extract real text bounding boxes and content:

```python
text_bboxes, texts = extract_text_bboxes(image_path)
# Returns:
# - text_bboxes: np.array shape (N, 4) with [x1, y1, x2, y2] coordinates
# - texts: list of recognized text strings
```

### Multi-Modal Fusion

M2Doc is a **multi-modal** document layout analysis model that combines:
- **Visual features**: CNN backbone (ResNet-50/101) extracts visual layout patterns
- **Text features**: OCR text bboxes provide semantic text layout information

The model requires BOTH inputs during inference. The script automatically:
1. Runs EasyOCR on the input image
2. Injects `text_bboxes` and `texts` into the test pipeline
3. Passes combined features to the model

### Pipeline Steps

```python
LoadImageFromFile()
   ↓
LoadAnnotationsMM(with_text=True)  # Loads text_bboxes + texts
   ↓
ResizeMM()  # Resizes image and scales text_bboxes
   ↓
PackDetInputsMM()  # Packs data for model
   ↓
DINO Model Inference
   ↓
Visualization
```

## Dataset & Classes

### DocLayNet (11 Classes - Pretrained)
1. Caption
2. Footnote
3. Formula
4. List-item
5. Page-footer
6. Page-header

7. Picture
8. Section-header
9. Table
10. Text
11. Title

### Uploading Your Dataset to Hugging Face

If you have an existing COCO dataset in the local layout (`data/<split>/images`, `data/annotations/m2doc_coco/*.json`, `data/annotations/ocr_annos/<split>/*.json`), you can publish it to the Hugging Face Hub for streaming:

```bash
python tools/upload_hf_dataset.py --repo-id xt2201/fci_doclayout --push
```

Key expectations for each sample in the Hub dataset:
- `image`: binary image payload (handled automatically by the upload script)
- `annotations`: COCO annotations serialised as JSON
- `text_bboxes`, `texts`, `text_labels`: JSON-serialised OCR metadata (optional but recommended)

Update `hf_dataset.repo_id` in `config.yml` if you publish the dataset under a different namespace.

### M2Doc Custom (10 Classes - Finetuned)
1. Text
2. Title
3. List-item
4. Table
5. Figure
6. Form
7. Footnote
8. Useless
9. Header
10. Footer

**Note:** The number of classes affects model architecture. Always use matching config file when loading checkpoints.

## Model Performance

### Pretrained Models (DocLayNet)
- **DINO-R50** (12 epochs): 89.3 mAP on DocLayNet test set
- **DINO-R101** (36 epochs): 90.8 mAP on DocLayNet test set

### Example Finetuned Model
After ~48K iterations (epoch 0) on custom Vietnamese dataset:
- **mAP@50**: 84.3%
- **Overall mAP**: 70.7%
- **Table Precision**: 92.3%
- **Figure Precision**: 89.7%
- **Text Precision**: 71.8%

View checkpoint metrics:
```bash
python src/training/checkpoint_info.py path/to/checkpoint.pth -v
```

## Configuration

### config.yml Structure

```yaml
training:
  model_config: "path/to/model_config.py"
  work_dir: "work_dirs/m2doc_finetune"
  resume: true
  resume_from_best: true
  use_doclaynet: false
  max_epochs: 12

  checkpoint:
    save_best: "coco/bbox_mAP_50"
    rule: "greater"
    max_keep_ckpts: 3
  
  train_dataloader:
    batch_size: 1
    num_workers: 8

hf_dataset:
  repo_id: "xt2201/fci_doclayout"
  local_root: "data"
  classes:
    - text
    - title
    - list-item
    - table
    - figure
    - form
    - footnote
    - useless
    - header
    - footer

huggingface:
  repo_id: "xt2201/finetune_m2doc"
  folder: "checkpoint"
  api_key_env: "HF_TOKEN"
  
wandb:
  enabled: false
  project: "finetune_m2doc"
  api_key_env: "WANDB_API_KEY"
```

### CLI Overrides

Most config values can be overridden via command line:

```bash
# Training with a custom configuration
python train.py --config-yaml experiments/v2.yml

# Inference  
python infer.py image.png --threshold 0.5 --model dino_r101
```

## Requirements

- Python 3.8+
- CUDA-capable GPU (recommended)
- ~3GB GPU memory for R50, ~5GB for R101
- ~15GB disk space for DocLayNet dataset
- Internet connection for:
  - First-time EasyOCR model download (~100MB)
  - HuggingFace checkpoint download (~1GB)
  - DocLayNet dataset download (optional, ~8GB)

## Troubleshooting

### Import Errors After Refactoring

**Error:** `ModuleNotFoundError` or `ImportError` even though the module exists

**Solution:** Clear Python cache files:
```bash
bash clean_cache.sh
```

This removes all `__pycache__` directories and `.pyc` files that may contain stale bytecode from before refactoring.

### MMDetection Import Errors

**Error:** `ModuleNotFoundError: No module named 'mmdet'`

**Solution:** Run the setup script:
```bash
bash setup_mmdet.sh
```

### Model Not Found in Registry

**Error:** `KeyError: 'DINO_w_M2Doc is not in the mmdet::model registry'`

**Solution:** The custom M2Doc models should be auto-imported in `train.py`. If you still see this error:
1. Verify MMDetection is installed: `python -c "import mmdet; print(mmdet.__version__)"`
2. Check if models are registered: `python -c "from mmdet.registry import MODELS; print('DINO_w_M2Doc' in MODELS)"`
3. Clear cache and retry: `bash clean_cache.sh`

This adds M2Doc's custom MMDetection to your Python path via a `.pth` file.

### Class Mismatch Errors

**Error:** Size mismatch when loading checkpoint (e.g., `torch.Size([10, 256])` vs `torch.Size([11, 256])`)

**Cause:** Using wrong config file (11-class DocLayNet config with 10-class finetuned checkpoint)

**Solution:** Specify matching config:
```bash
python infer.py image.png \
  --local-checkpoint work_dirs/m2doc_finetune/best_*.pth \
  --local-config work_dirs/m2doc_finetune/dino-4scale_w_m2doc_r50_vi_10class.py
```

### Wrong Labels in Visualization

**Symptom:** Model detects Table but displays as "List-item"

**Cause:** Label mapping mismatch between model classes and visualization

**Solution:** This is now fixed in `src/visualization/drawer.py`. The code automatically uses M2Doc 10-class mapping by default.

### Too Many/Few Detections

**Issue:** Too many overlapping boxes or no detections

**Solution:** Adjust confidence threshold:
```bash
# Higher threshold (fewer boxes, higher confidence)
python infer.py image.png --threshold 0.5

# Lower threshold (more boxes, include low confidence)
python infer.py image.png --threshold 0.1
```

Recommended thresholds:
- **Pretrained models**: 0.3-0.5
- **Finetuned models**: 0.3-0.5 (adjust based on your validation metrics)

### OCR Issues

**Problem:** EasyOCR not detecting text

**Solutions:**
- Check image quality and resolution
- Verify GPU availability: `python -c "import torch; print(torch.cuda.is_available())"`
- Try CPU mode: Edit `src/ocr/easyocr_engine.py` and set `gpu=False`

### Training Out of Memory

**Error:** `CUDA out of memory`

**Solutions:**
1. Reduce batch size in `config.yml`:
   ```yaml
   train_dataloader:
     batch_size: 1  # Reduce if needed
   ```

2. Use gradient accumulation
3. Use smaller backbone (R50 instead of R101)
4. Enable mixed precision training

## Additional Tools

### Checkpoint Information Tool

Inspect training checkpoints and extract all metrics:

```bash
# Basic information
python src/training/checkpoint_info.py work_dirs/m2doc_finetune/best_coco_bbox_mAP_50_epoch_0.pth

# Detailed metrics (mAP, class-wise precision, timing)
python src/training/checkpoint_info.py work_dirs/m2doc_finetune/best_coco_bbox_mAP_50_epoch_0.pth -v
```

**Output includes:**
- Training progress (epoch, iteration)
- Best score and checkpoint path
- Dataset information (classes, size)
- All validation metrics (mAP@50, mAP@75, class-wise precision)

See `docs/CHECKPOINT_INFO.md` (optional) for complete documentation.

### Hugging Face Dataset Uploader

Convert the local COCO dataset (with OCR metadata) into a Hugging Face dataset and push it to the hub:

```bash
python tools/upload_hf_dataset.py --repo-id xt2201/fci_doclayout --push
```

Options:
- `--skip-test` to omit the test split
- `--private` to create a private dataset
- `--token-env` to point at a custom environment variable (defaults to `HF_TOKEN`)

The resulting dataset is fully compatible with the streaming loader in `src/data/hf_dataset_loader.py`.

## References

- M2Doc Paper: https://arxiv.org/abs/2407.04493
- M2Doc Repository: https://github.com/johnning2333/M2Doc
- EasyOCR: https://github.com/JaidedAI/EasyOCR
- DocLayNet Dataset: https://github.com/DS4SD/DocLayNet

## Development

### Code Organization

This project follows a modular architecture:

- **`src/`**: All reusable modules organized by functionality
- **Root scripts**: Entry points (`train.py`, `infer.py`, `app.py`)
- **Configs**: Centralized in `config.yml` with CLI overrides
- **Hooks**: Extensible training hooks in `src/training/hooks/`

### Adding New Features

1. **New OCR Engine**: Implement `src/ocr/base.py` interface
2. **Custom Hook**: Extend `mmengine.hooks.Hook` in `src/training/hooks/`
3. **New Model**: Add config to `config.yml` under `inference.models`
4. **Data Preprocessing**: Add to `src/data/` and update pipeline

### Testing

```bash
# Test OCR
python -c "from src.ocr_compat import extract_text_bboxes; print(extract_text_bboxes('data_infer/p31.png'))"

# Test model loading
python -c "from src.models import load_mmdet_model; print('Model loaded')"

# Test checkpoint info
python src/training/checkpoint_info.py work_dirs/m2doc_finetune/best_*.pth -v
```

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project builds on:
- **M2Doc**: [Apache License 2.0](https://github.com/johnning2333/M2Doc/blob/main/LICENSE)
- **MMDetection**: [Apache License 2.0](https://github.com/open-mmlab/mmdetection/blob/main/LICENSE)

Custom code in this repository follows the same Apache License 2.0.

## Citation

If you use this code or M2Doc in your research, please cite:

```bibtex
@article{liu2024m2doc,
  title={M2Doc: A Multi-Modal Fusion Approach for Document Layout Analysis},  
  author={Liu, Ning and Chen, Zhe and others},
  journal={arXiv preprint arXiv:2407.04493},
  year={2024}
}
```

## Acknowledgments

- [M2Doc](https://github.com/johnning2333/M2Doc) team for the original implementation
- [MMDetection](https://github.com/open-mmlab/mmdetection) for the detection framework
- [EasyOCR](https://github.com/JaidedAI/EasyOCR) for OCR capabilities
- [Weights & Biases](https://wandb.ai/) for experiment tracking
- [HuggingFace](https://huggingface.co/) for model hosting
