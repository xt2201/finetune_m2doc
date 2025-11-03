#!/bin/bash
# Wrapper script to run training with proper environment variables
# This fixes TensorFlow/PyTorch memory allocation conflicts

export TF_ENABLE_ONEDNN_OPTS=0

# Run training with all arguments passed through
python train.py "$@"
