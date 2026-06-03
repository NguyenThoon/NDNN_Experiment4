#!/bin/bash -l

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=0-2:00:00
#SBATCH --mail-type=ALL
#SBATCH --job-name="Setup_JAX_Exp4"
#SBATCH -p short_gpu
#SBATCH --gpus-per-task=1
#SBATCH --output=logs/setup_exp4_%j.out
#SBATCH --error=logs/setup_exp4_%j.err

echo "Job ID: $SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "Start: $(date)"

cd /rhome/tnguy1340/Github/NDNN_Experiment4
mkdir -p logs

bash setup_jax_gpu.sh

echo "End: $(date)"
