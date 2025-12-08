================================================================================
BIOMASS PREDICTION: SEGMENTATION → LINEAR REGRESSION
Paper: "Semi-supervised dry herbage mass estimation..."
================================================================================

APPROACH:
Phase 1: Train DeepLabV3+ on synthetic data → segment grass/clover/weed
Phase 2: Extract features from real images → train Ridge regression → predict biomass

CURRENT STATUS: Phase 1 trained (mIoU=0.757), ready for Phase 2

================================================================================
PHASE 1: SEGMENTATION MODEL (COMPLETE ✓)
================================================================================

Model: DeepLabV3+ dual-head (Xception-65 backbone)
- Head 1: 4-class segmentation (background, grass, clover, weed)
- Head 2: Height map prediction
- Loss: CE(seg) + sqrt(MSE(height))

Config: configs/experiments/phase1_synthetic_seg.yaml
- Backbone: xception65 (paper-exact)
- Optimizer: Adam, lr=7.3e-6, batch=32 (8×4 GPUs)
- Training: 20k iterations, mixed precision (fp16)
- Data: 768×768 synthetic images

Best Checkpoint:
- experiments/phase1_synthetic_deeplabv3_xception65_dualhead_v9/checkpoints/phase1-synthetic-epoch=98-val_miou=0.7571.ckpt
- Validation mIoU: 0.757 (target: ≥0.7) ✓

Resume Training:
sbatch train_phase1_synthetic.slurm  # Uses checkpoint if RESUME_CKPT set

Inference:
python inference_phase1.py --checkpoint <path> --data_dir <images> --num_samples 10

================================================================================
PHASE 2: FEATURE EXTRACTION + REGRESSION (TODO)
================================================================================

Step 1: Extract 9 features per image
python scripts/extract_seg_features.py \
    --checkpoint experiments/.../best.ckpt \
    --data_dir dataset/train \
    --output_dir dataset/seg_features/train \
    --csv dataset/train.csv

Features (9 total):
- Pixel %: background, grass, clover, weed (4)
- Mean softmax probs: 4 classes (4)
- Mean height: vegetation density (1)

Step 2: Train Ridge regression
python scripts/train_linear_biomass.py \
    --features_dir dataset/seg_features/train \
    --train_csv dataset/train.csv \
    --output_dir models/linear_regression

Output: 5 models (Dry_Total_g, GDM_g, Dry_Green_g, Dry_Dead_g, Dry_Clover_g)
Target: Weighted R² ≥ 0.3

================================================================================
KEY FILES
================================================================================

Models:
- models/xception65_encoder.py - Xception-65 backbone (1024 ch output)
- models/DeepLabDualHead.py - Dual-head architecture
- models/DeepLabSyntheticModule.py - Lightning training module

Scripts:
- main_phase1_synthetic_seg.py - Phase 1 training
- inference_phase1.py - Visualize segmentation predictions
- scripts/extract_seg_features.py - Phase 2 feature extraction
- scripts/train_linear_biomass.py - Phase 2 regression

Config:
- configs/experiments/phase1_synthetic_seg.yaml
- train_phase1_synthetic.slurm

Data:
- dataset/synthetic/generated/ - Synthetic training data
- dataset/grassclover/biomass_data/ - Real CSIRO images

================================================================================
FIXES APPLIED
================================================================================

1. Backbone: ResNet-34 → Xception-65 (paper-exact)
2. Channels: Fixed timm xception65 (256 low, 1024 high)
3. Optimizer: SGD → Adam (paper)
4. Batch: Scaled to 32 for 80GB H100 GPUs
5. Memory: fp16 + gradient accumulation (4 steps)
6. DDP: Added unused parameter detection
7. Resume: Fixed early stopping for checkpoint resumption

================================================================================



