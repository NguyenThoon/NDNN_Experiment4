# Experiment 4: Shock Generation

This folder implements Experiment 4 from Lorin & Novruzi, "Non-diffusive neural
network method for hyperbolic conservation laws." The experiment uses the
inviscid Burgers equation

```text
u_t + (u^2/2)_x = 0
```

on `x in (-1, 2)`. The initial subdomains are `(-1, 1/2)`, `(1/2, 3/2)`, and
`(3/2, 2)`. A true shock starts at `x=3/2`, while the discontinuity line starting
at `x=1/2` is artificial at early times and becomes meaningful after shock
generation.

The paper text states `T=0.5`, but Figure 8 uses final time `T=3/5` and plots to
about `0.6`. This implementation defaults to `--t-final 0.6`.

## Files

- `experiment4.py`: trains the three-network/two-line NDNN model.
- `plot_experiment4.py`: loads trained parameters and generates Figures 7 and 8
  style plots.
- `run_experiment4.slurm`: HPCC GPU training and plotting job.
- `setup_jax_gpu.sh`: creates/reuses `.venv` and installs JAX GPU dependencies.
- `setup_jax_gpu.slurm`: submits the setup script as a GPU Slurm job.

## HPCC Setup

From the repository root on HPCC:

```bash
sbatch setup_jax_gpu.slurm
```

The setup script uses the same project-level `.venv` convention as Experiment 1.
It prints the Python path, JAX versions, visible devices, and default backend.

For a CPU-only Python environment, the basic dependencies are listed in
`requirements.txt`.

## HPCC Training

Submit:

```bash
sbatch run_experiment4.slurm
```

Outputs are saved to:

```text
outputs/experiment4/${SLURM_JOB_ID}/
```

Logs are written to:

```text
logs/
```

## Local CPU Debug Run

For a quick sanity check with tiny settings:

```bash
python experiment4.py \
  --epochs 1000 \
  --n-pde 200 \
  --n-rh 200 \
  --n-ic 200 \
  --hidden-layers 1 \
  --neurons 30 \
  --lr 2e-3 \
  --t-final 0.6 \
  --outdir outputs/experiment4/local_debug

python plot_experiment4.py \
  --indir outputs/experiment4/local_debug
```

## Main Outputs

- `loss_history.csv`: total, PDE, Rankine-Hugoniot, and initial-condition loss
  terms.
- `model_params.npz`: trained network weights.
- `metadata.json`: run settings needed for plotting.
- `line_data.npz`: learned discontinuity lines on a dense time grid.
- `plot_data.npz`: reconstructed plotting arrays.
- `fig7_loss.png`: loss function versus epoch.
- `fig7_spacetime.png`: reconstructed space-time NDNN solution.
- `fig7_combined.png`: paper-style Figure 7 layout.
- `fig8_solution_final.png`: initial condition and final-time solution.
- `fig8_discontinuity_lines.png`: learned discontinuity lines.
- `fig8_flux_jump.png`: paper-style flux jumps along the discontinuity lines.
- `fig8_combined.png`: paper-style Figure 8 layout.

## Expected Qualitative Behavior

The loss should decrease. The space-time plot should show the initial shock from
`x=3/2` and a generated shock associated with the line starting at `x=1/2`.
The first plotted flux jump should be near zero before shock generation and
increase later. The second plotted flux jump should be roughly constant because
the shock starting at `x=3/2` has approximately constant strength. For matching
the article's Figure 8 orientation, `plot_experiment4.py` displays
`f(u_left)-f(u_right)`. The raw Rankine-Hugoniot convention
`f(u_right)-f(u_left)` is also saved in `plot_data.npz`.
