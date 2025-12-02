#!/bin/bash
set -e

# Load environment variables from .env
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

# Set Kaggle API token from .env
export KAGGLE_API_TOKEN="${KAGGLE_KEY}"

# Configuration
COMPETITION="csiro-biomass"
CHECKPOINT="checkpoint/biomass-epoch=90-val_r2=0.6492.ckpt"
MODEL_DATASET="biomass-model-v1"
NOTEBOOK_FILE="kaggle_inference.ipynb"
FORCE_REUPLOAD=${1:-false}  # Pass "true" to force complete re-upload

# Get username from .env or fallback
USERNAME="${KAGGLE_USERNAME:-khayrulbuet13}"

echo "→ Uploading checkpoint..."
TEMP_MODEL="./temp_model_upload"
rm -rf "$TEMP_MODEL" && mkdir -p "$TEMP_MODEL"

# Always copy checkpoint (this changes)
cp "$CHECKPOINT" "$TEMP_MODEL/"

# Check if dataset exists (has SAM3 already)
DATASET_EXISTS=0
if kaggle datasets list --mine 2>/dev/null | grep -q "$MODEL_DATASET"; then
    DATASET_EXISTS=1
fi

if [ "$FORCE_REUPLOAD" = "true" ] || [ "$DATASET_EXISTS" -eq "0" ]; then
    # First upload OR force - include SAM3 weights
    echo "  First upload - packaging SAM3 weights (~3.3GB)..."
    echo "  (SAM3 code will be installed from GitHub in notebook)"
    
    # Copy SAM3 pre-trained weights from HuggingFace cache
    SAM3_CACHE=$(ls -d ~/.cache/huggingface/hub/models--facebook--sam3/snapshots/*/ | head -1)
    if [ -d "$SAM3_CACHE" ]; then
        echo "  Copying SAM3 weights from HF cache..."
        cp -L "$SAM3_CACHE"/*.pt "$TEMP_MODEL/" 2>/dev/null || true
        cp -L "$SAM3_CACHE"/*.json "$TEMP_MODEL/" 2>/dev/null || true
    else
        echo "  ⚠️  Warning: SAM3 weights not found in HF cache!"
    fi
else
    echo "  Dataset exists - skipping SAM3 weights (only updating checkpoint)"
fi

cat > "$TEMP_MODEL/dataset-metadata.json" << EOF
{
  "title": "$MODEL_DATASET",
  "id": "$USERNAME/$MODEL_DATASET",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF

kaggle datasets version -p "$TEMP_MODEL" -m "Updated" --dir-mode zip 2>/dev/null || \
  kaggle datasets create -p "$TEMP_MODEL" --dir-mode zip 2>&1 | grep -v "already in use" || true
rm -rf "$TEMP_MODEL"
echo "✓ Dataset: kaggle.com/datasets/$USERNAME/$MODEL_DATASET"

echo "→ Uploading notebook..."
TEMP_NOTEBOOK="./temp_notebook_upload"
rm -rf "$TEMP_NOTEBOOK" && mkdir -p "$TEMP_NOTEBOOK"

VAL_R2=$(echo $CHECKPOINT | grep -oP 'val_r2=\K[0-9]+\.[0-9]+')
VAL_R2_SLUG=$(echo $VAL_R2 | tr '.' '-')
KERNEL_SLUG="csiro-biomass-inference-r-${VAL_R2_SLUG}"
CODE_FILE="${KERNEL_SLUG}.ipynb"

cp "$NOTEBOOK_FILE" "$TEMP_NOTEBOOK/$CODE_FILE"

cat > "$TEMP_NOTEBOOK/kernel-metadata.json" << EOF
{
  "id": "$USERNAME/$KERNEL_SLUG",
  "title": "CSIRO Biomass Inference (R²=$VAL_R2)",
  "code_file": "$CODE_FILE",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "dataset_sources": ["$USERNAME/$MODEL_DATASET"],
  "competition_sources": ["$COMPETITION"],
  "kernel_sources": []
}
EOF

kaggle kernels push -p "$TEMP_NOTEBOOK" 2>&1 | grep -E "(successfully|Error|version)"
rm -rf "$TEMP_NOTEBOOK"

echo "✓ Notebook: https://www.kaggle.com/code/$USERNAME/$KERNEL_SLUG"
echo ""
echo "Next: Edit notebook → Settings (GPU T4 x2, Internet ON) → Save & Run All → Submit"