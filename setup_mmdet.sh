#!/bin/bash
# Setup script for M2Doc MMDetection
# This script installs the custom MMDetection package from M2Doc

set -e

# Get script directory and change to project root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=========================================="
echo "Setting up M2Doc MMDetection"
echo "=========================================="
echo "Working directory: $(pwd)"

# Check if M2Doc directory exists
if [ ! -d "M2Doc/mmdetection" ]; then
    echo "❌ Error: M2Doc/mmdetection directory not found!"
    echo "Please clone M2Doc repository first:"
    echo "  git clone https://github.com/johnning2333/M2Doc.git"
    exit 1
fi

echo "✓ Found M2Doc/mmdetection directory"

# Install MMDetection dependencies first
echo ""
echo "📦 Installing MMDetection dependencies..."
pip install -U matplotlib numpy pycocotools scipy shapely six terminaltables

# Add MMDetection to Python path permanently via pth file
SITE_PACKAGES=$(python -c "import site; print(site.USER_SITE)")
mkdir -p "$SITE_PACKAGES"
MMDET_PATH=$(realpath M2Doc/mmdetection)
echo "$MMDET_PATH" > "$SITE_PACKAGES/mmdet.pth"

echo ""
echo "✓ Added MMDetection to Python path: $MMDET_PATH"

# Verify installation
echo ""
echo "🔍 Verifying installation..."
if python -c "import mmdet; print(f'✓ mmdet version: {mmdet.__version__}')" 2>/dev/null; then
    echo ""
    echo "=========================================="
    echo "✅ MMDetection setup completed successfully!"
    echo "=========================================="
else
    echo ""
    echo "❌ Installation verification failed!"
    exit 1
fi
