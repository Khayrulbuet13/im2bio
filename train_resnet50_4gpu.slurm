#!/bin/bash
#SBATCH --job-name=resnet50_4gpu
#SBATCH --output=logs/resnet50_4gpu_%j.out
#SBATCH --error=logs/resnet50_4gpu_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=256GB
#SBATCH --time=48:00:00
#SBATCH --partition=pbatch

# Job information
echo "=================================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURMD_NODENAME"
echo "Start Time: $(date)"
echo "=================================================="

# Create logs directory if it doesn't exist
mkdir -p logs

# Activate virtual environment
echo "Activating virtual environment..."
source ~/.virtualenvs/im2bio/bin/activate

# Set environment variables for optimal performance
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=5
export OMP_NUM_THREADS=8

# Print GPU information
echo "GPU Information:"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

# Print configuration
echo ""
echo "Training Configuration:"
echo "  - Nodes: $SLURM_NNODES"
echo "  - GPUs per node: 4"
echo "  - Total GPUs: 4"
echo "  - CPUs per task: $SLURM_CPUS_PER_TASK"
echo "  - Memory: 256GB"
echo ""

# Navigate to project directory
cd /g/g90/islam11/simulations/im2bio/biomass_prediction

# Run training with srun for proper multi-GPU setup
echo "Starting training..."
echo "=================================================="

srun python main_resnet50.py \
    --config configs/experiments/resnet50_fpn_4gpu.yaml

# Capture exit code
EXIT_CODE=$?

echo "=================================================="
echo "End Time: $(date)"
echo "Exit Code: $EXIT_CODE"
echo "=================================================="

exit $EXIT_CODE

