#!/bin/bash
# Script to reproduce the exact run from d6195bb31 (val R² = 0.6113)
#
# IMPLEMENTATION SUMMARY:
# - Features: Pre-cached SAM3 multi-scale (3 scales × 256-dim, no augmentation)
# - Backbone: SAM3 frozen encoder (images: 1008×1008, normalized [-1,1])
# - Model: AttentionBiomassRegressor (8-head attention, 924K params)
#   * Each of 5 targets has learnable query attending to all scales
#   * Separate regression head per target (256→128→1)
# - Loss: Constraint-aware MSE (λ=0.05) with target weighting
# 
# Run parameters:
# - constraint_lambda: 0.05
# - input_dim: (3, 256) - 3-scale features
# - Train/Val split: 285/72 samples
# - Best epoch: 115

python main.py \
  --use_attention \
  --features_subdir multiscale_v1 \
  --lr 0.001 \
  --constraint_lambda 0.05 \
  --batch_size 32 \
  --dropout 0.3 \
  --hidden_dims 512 256 128 \
  --num_heads 8 \
  --patience 15 \
  --epochs 1000 \
  --stratify_by State \
  --val_size 0.2 \
  --num_workers 4 \
  --no_comet

echo ""
echo "=========================================="
echo "Reproduction attempt complete!"
echo "=========================================="
echo "Expected results from d6195bb31:"
echo "  - Train samples: 285"
echo "  - Val samples: 72"
echo "  - Best val R²: 0.6113 (around epoch 115)"
echo "  - Model params: 924K"
echo "=========================================="

