#!/bin/bash
# Download SAM3 dependencies for Kaggle offline use
# This script downloads wheels, SAM3 repository, and BPE vocabulary

set -e  # Exit on error

echo "=========================================="
echo "SAM3 Dependencies Download Script"
echo "=========================================="

# Base directory
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET_DIR="${BASE_DIR}/sam3_dependencies"

# Clean and create directory structure
echo ""
echo "Creating directory structure..."
rm -rf "${DATASET_DIR}"
mkdir -p "${DATASET_DIR}/wheels"

# Download Python wheels
echo ""
echo "Downloading Python wheels..."
echo "Target: Python 3.11, Linux (manylinux)"
cd "${DATASET_DIR}/wheels"

# Download wheels for Linux/Python 3.11 (matches Kaggle environment)
# iopath is a SAM3 dependency not pre-installed on Kaggle
pip download \
    --platform manylinux2014_x86_64 \
    --platform manylinux_2_17_x86_64 \
    --platform manylinux2010_x86_64 \
    --platform any \
    --python-version 311 \
    --only-binary=:all: \
    --no-deps \
    decord pycocotools iopath portalocker ftfy regex

# Also download numpy (dependency of decord) matching Kaggle's version
echo "Downloading numpy==1.26.0 (matches SAM3 requirement)..."
pip download \
    --platform manylinux2014_x86_64 \
    --platform manylinux_2_17_x86_64 \
    --python-version 311 \
    --only-binary=:all: \
    numpy==1.26.0

echo "✓ Wheels downloaded: $(ls -1 | wc -l) files"

# Clone SAM3 repository
echo ""
echo "Cloning SAM3 repository..."
cd "${DATASET_DIR}"
git clone https://github.com/facebookresearch/sam3.git sam3_package
echo "✓ SAM3 repository cloned"

# Download BPE vocabulary
echo ""
echo "Downloading BPE vocabulary file..."
mkdir -p "${DATASET_DIR}/sam3_package/sam3/assets"
wget -q -O "${DATASET_DIR}/sam3_package/sam3/assets/bpe_simple_vocab_16e6.txt.gz" \
    https://github.com/openai/CLIP/raw/main/clip/bpe_simple_vocab_16e6.txt.gz
echo "✓ BPE vocabulary downloaded"

# Create README
echo ""
echo "Creating README..."
cat > "${DATASET_DIR}/README.md" << 'EOF'
# SAM3 Dependencies for Kaggle

This dataset contains all dependencies needed to run SAM3 model inference on Kaggle without internet access.

## Contents

### 1. Python Wheels (`wheels/`)
- `decord` - Video/image decoding library
- `pycocotools` - COCO dataset tools
- `numpy==1.26.0` - NumPy matching SAM3 requirements

### 2. SAM3 Package (`sam3_package/`)
Complete SAM3 repository from https://github.com/facebookresearch/sam3

### 3. BPE Vocabulary (`sam3_package/sam3/assets/`)
- `bpe_simple_vocab_16e6.txt.gz` - CLIP BPE vocabulary for text tokenization

## Usage on Kaggle

### Install Dependencies
```python
# Install wheels
!pip install --no-index --find-links /kaggle/input/sam3-dependencies/wheels decord pycocotools

# Install SAM3
!cd /kaggle/input/sam3-dependencies/sam3_package && pip install -e .
```

### Import SAM3
```python
import sys
sys.path.insert(0, '/kaggle/input/sam3-dependencies/sam3_package')
from sam3.model_builder import build_sam3_image_model
```

## Version Info
- Python: 3.11
- Platform: Linux (manylinux)
- Created: $(date -u +"%Y-%m-%d %H:%M:%S UTC")

## License
SAM3 is licensed under Apache 2.0
EOF

echo "✓ README created"

# Display summary
echo ""
echo "=========================================="
echo "Download Complete!"
echo "=========================================="
echo "Dataset location: ${DATASET_DIR}"
echo ""
echo "Contents:"
echo "  Wheels: $(ls -1 "${DATASET_DIR}/wheels" | wc -l) files"
echo "  SAM3 package: $(du -sh "${DATASET_DIR}/sam3_package" | cut -f1)"
echo "  Total size: $(du -sh "${DATASET_DIR}" | cut -f1)"
echo ""
echo "Next steps:"
echo "  1. Run: bash verify_dataset.sh"
echo "  2. Run: python test_notebook_offline.py"
echo "  3. Upload to Kaggle (see UPLOAD_INSTRUCTIONS.md)"
echo "=========================================="

