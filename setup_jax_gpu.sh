#!/bin/bash -l

set -euo pipefail

module purge
module load extra
module load cuda/11.4
module load gcc/9.2.1
module load miniconda3/py39_4.12.0

cd /rhome/tnguy1340/Github/NDNN_Experiment4

if [ ! -d ".venv" ]; then
    python -m venv .venv
fi

source .venv/bin/activate

python -m pip install --upgrade pip setuptools wheel

# Install CUDA-enabled JAX. Adjust this line if your HPCC driver/CUDA stack
# requires a different JAX wheel.
python -m pip install -U "jax[cuda12]"
python -m pip install optax numpy matplotlib pandas

echo "Python path:"
which python

python - << 'EOF'
import jax
import jaxlib
print("jax version:", jax.__version__)
print("jaxlib version:", jaxlib.__version__)
print("jax devices:", jax.devices())
print("default backend:", jax.default_backend())
EOF
