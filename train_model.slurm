#!/bin/bash
#SBATCH --job-name=resnet50_biomass_train
#SBATCH --output=logs/slurm/resnet50_%j.out
#SBATCH --error=logs/slurm/resnet50_%j.err
#SBATCH --partition=pbatch
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=10:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=islam11@llnl.gov

# Job information
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Partition: $SLURM_JOB_PARTITION"
echo "Node: $SLURM_NODELIST"
echo "GPUs Requested: $SLURM_GPUS"
echo "Started at: $(date)"
echo "=========================================="

# Create log directory if it doesn't exist
mkdir -p logs/slurm

# Navigate to project directory
cd /g/g90/islam11/simulations/im2bio/biomass_prediction || exit 1

# Activate virtual environment
echo "Activating virtual environment..."
source ~/.virtualenvs/im2bio/bin/activate

# Load environment variables
if [ -f .env ]; then
    echo "Loading environment variables from .env..."
    export $(grep -v '^#' .env | xargs)
fi

# Check Python and packages
echo "Python version: $(python --version)"
echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "Number of GPUs: $(python -c 'import torch; print(torch.cuda.device_count())')"

# Check GPU status
echo "=========================================="
echo "GPU Status:"
nvidia-smi
echo "=========================================="

# Set environment variables for optimal multi-GPU performance
export PYTHONUNBUFFERED=1
export CUDA_LAUNCH_BLOCKING=0  # Enable async kernel launches for better performance

# Run ResNet50 training
echo "Starting ResNet50 FPN training (4 GPUs)..."
python main_resnet50.py \
    --config configs/experiments/resnet50_fpn.yaml

# Capture exit code
EXIT_CODE=$?

echo "=========================================="
echo "Training finished with exit code: $EXIT_CODE"
echo "Finished at: $(date)"
echo "=========================================="

# Deactivate virtual environment
deactivate

exit $EXIT_CODE


