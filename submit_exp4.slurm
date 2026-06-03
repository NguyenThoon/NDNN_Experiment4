#!/bin/bash -l

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0-2:00:00
#SBATCH --mail-type=ALL
#SBATCH --job-name="NDNN_Exp4"
#SBATCH -p short_gpu
#SBATCH --gpus-per-task=1
#SBATCH --output=logs/experiment4_%j.out
#SBATCH --error=logs/experiment4_%j.err

echo "Job ID: $SLURM_JOB_ID"
echo "Running on host: $(hostname)"
echo "Start time: $(date)"

module purge
module load extra
module load cuda/11.4
module load gcc/9.2.1
module load miniconda3/py39_4.12.0

cd /rhome/tnguy1340/Github/NDNN_Experiment4
mkdir -p logs
source .venv/bin/activate

echo "Python path:"
which python

echo "GPU check:"
nvidia-smi

echo "JAX check:"
python - << 'EOF'
import jax
import jaxlib
print("jax version:", jax.__version__)
print("jaxlib version:", jaxlib.__version__)
print("jax devices:", jax.devices())
print("default backend:", jax.default_backend())
EOF

RUN_DIR="outputs/experiment4/${SLURM_JOB_ID}"
mkdir -p "$RUN_DIR"

python ndnn_experiment4.py \
    --epochs 50000 \
    --n-pde 900 \
    --n-rh 900 \
    --n-ic 900 \
    --hidden-layers 1 \
    --neurons 30 \
    --lr 2e-3 \
    --t-final 0.6 \
    --seed 0 \
    --outdir "$RUN_DIR"

python plot_experiment4.py \
    --indir "$RUN_DIR" \
    --outdir "$RUN_DIR"

echo "End time: $(date)"
