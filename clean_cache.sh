#!/bin/bash
# Clean Python cache files
# Run this after refactoring or if you encounter import errors

echo "🧹 Cleaning Python cache files..."

# Remove all __pycache__ directories
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null

# Remove all .pyc files
find . -type f -name "*.pyc" -delete 2>/dev/null

# Remove all .pyo files (optimized bytecode)
find . -type f -name "*.pyo" -delete 2>/dev/null

echo "✅ Cache cleaned successfully!"
echo ""
echo "Tip: Run this script if you encounter import errors after refactoring."
