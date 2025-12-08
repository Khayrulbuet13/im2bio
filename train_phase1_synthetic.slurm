#!/bin/bash
#SBATCH --job-name=phase1_synthetic_seg
#SBATCH --output=logs/phase1_synthetic_%j.out
#SBATCH --error=logs/phase1_synthetic_%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4
#SBATCH --mem=32G
#SBATCH --partition=pbatch

# Load environment
source ~/.virtualenvs/im2bio/bin/activate

# Create logs directory if it doesn't exist
mkdir -p logs

# Change to project directory
cd /g/g90/islam11/simulations/im2bio/biomass_prediction

# Print job info
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "Working directory: $(pwd)"

# Print GPU info
nvidia-smi

# Run Phase 1 training
echo ""
echo "Starting Phase 1: Synthetic Segmentation Training"
echo "=================================================="

# Optional: Resume from checkpoint (uncomment and set path to resume)
RESUME_CKPT="experiments/phase1_synthetic_deeplabv3_xception65_dualhead_v9/checkpoints/phase1-synthetic-epoch=98-val_miou=0.7571.ckpt"

if [ -n "$RESUME_CKPT" ]; then
    echo "Resuming from checkpoint: $RESUME_CKPT"
    python main_phase1_synthetic_seg.py \
        --config configs/experiments/phase1_synthetic_seg.yaml \
        --devices 4 \
        --resume "$RESUME_CKPT"
else
    python main_phase1_synthetic_seg.py \
        --config configs/experiments/phase1_synthetic_seg.yaml \
        --devices 4
fi

echo ""
echo "Training complete"
echo "End time: $(date)"

