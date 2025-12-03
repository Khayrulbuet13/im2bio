#!/bin/bash
# Script to reproduce the exact run from d6195bb31 (val R² = 0.6319)
#
# IMPLEMENTATION SUMMARY:
# - Features: Pre-cached SAM3 multi-scale (3 scales × 256-dim, no augmentation)
# - Backbone: SAM3 frozen encoder (images: 1008×1008, normalized [-1,1])
# - Model: AttentionBiomassRegressor (8-head attention, 924K params)
#   * Each of 5 targets has learnable query attending to all scales
#   * Separate regression head per target (256→128→1)
# - Loss: Constraint-aware MSE (λ=0.05) with target weighting
# 
# Expected results:
# - constraint_lambda: 0.05
# - input_dim: (3, 256) - 3-scale features
# - Train/Val split: 285/72 samples
# - Best epoch: 111-115
# - Model params: 924K
#
python main.py --config configs/experiments/reproduce.yaml

echo ""
echo "=========================================="
echo "Reproduction attempt complete!"
echo "=========================================="
echo "Expected results:"
echo "  - Train samples: 285"
echo "  - Val samples: 72"
echo "  - Best val R²: 0.6319 (around epoch 111-115)"
echo "  - Model params: 924,933"
echo "=========================================="
