"""Experiment 4: NDNN shock generation for inviscid Burgers' equation.

Training script for the three-subdomain, two-line setup in Lorin & Novruzi's
Experiment 4.
"""

import argparse
import csv
import json
import os
from typing import Dict, List, Tuple

import jax

# Use double precision for better numerical stability in PDE training.
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import optax


# Spatial domain boundaries and initial line positions for the shock geometry.
A = -1.0
B = 2.0
N1_0 = 0.5
N2_0 = 1.5


Params = List[Tuple[jnp.ndarray, jnp.ndarray]]
ModelParams = Dict[str, Params]


def flux(u):
    """Flux function for inviscid Burgers' equation."""
    return 0.5 * u**2


def u0(x):
    """Initial condition: smooth profile left of x=1.5, constant right of x=1.5."""
    smooth = 0.75 - jnp.tanh(2.0 * x)
    return jnp.where(x < 1.5, smooth, -0.5)


def init_mlp_params(key, layer_sizes):
    """Initialize MLP weights and biases with Glorot uniform scaling."""
    params = []
    keys = jax.random.split(key, len(layer_sizes) - 1)
    for subkey, in_dim, out_dim in zip(keys, layer_sizes[:-1], layer_sizes[1:]):
        limit = jnp.sqrt(6.0 / (in_dim + out_dim))
        w = jax.random.uniform(subkey, (in_dim, out_dim), minval=-limit, maxval=limit)
        b = jnp.zeros((out_dim,))
        params.append((w, b))
    return params


def mlp_apply(params, inputs):
    """Run the MLP forward pass with tanh activations in hidden layers."""
    z = inputs
    for w, b in params[:-1]:
        z = jnp.tanh(z @ w + b)
    w, b = params[-1]
    return z @ w + b


def solution_net(params, x, t):
    """Evaluate a solution network at a point (x,t)."""
    return mlp_apply(params, jnp.stack([x, t])).squeeze()


def raw_line_net(params, t):
    """Evaluate a line parametrization network at time t."""
    return mlp_apply(params, jnp.array([t])).squeeze()


def line_position(params, x0, t):
    """Compute the moving line location as x0 + t * f(t)."""
    return x0 + t * raw_line_net(params, t)


def make_layer_sizes(input_dim, hidden_layers, neurons, output_dim=1):
    """Build a list of layer sizes for the MLP constructor."""
    return [input_dim] + [neurons] * hidden_layers + [output_dim]


def init_params(seed, hidden_layers, neurons):
    """Initialize all neural networks for the three regions and two lines."""
    keys = jax.random.split(jax.random.PRNGKey(seed), 5)
    sol_sizes = make_layer_sizes(2, hidden_layers, neurons)
    line_sizes = make_layer_sizes(1, hidden_layers, neurons)
    return {
        "N1": init_mlp_params(keys[0], sol_sizes),
        "N2": init_mlp_params(keys[1], sol_sizes),
        "N3": init_mlp_params(keys[2], sol_sizes),
        "n1": init_mlp_params(keys[3], line_sizes),
        "n2": init_mlp_params(keys[4], line_sizes),
    }


def make_training_points(seed, t_final, n_pde, n_rh, n_ic):
    """Generate random training points for PDE residuals, shock conditions, and ICs."""
    key = jax.random.PRNGKey(seed)
    key_pde, key_rh, key_ic = jax.random.split(key, 3)

    pde_raw = jax.random.uniform(key_pde, (n_pde, 2))
    rh_t = t_final * jax.random.uniform(key_rh, (n_rh,))
    ic_s = jax.random.uniform(key_ic, (n_ic,))

    return {
        "pde_s": pde_raw[:, 0],
        "pde_t": t_final * pde_raw[:, 1],
        "rh_t": rh_t,
        "ic_s": ic_s,
    }


def line1(params, t):
    """Evaluate the first moving line n1(t)."""
    return line_position(params["n1"], N1_0, t)


def line2(params, t):
    """Evaluate the second moving line n2(t)."""
    return line_position(params["n2"], N2_0, t)


def transform_1(n1, s):
    """Map the unit interval s to the first spatial subdomain [A, n1]."""
    return (n1 - A) * s + A


def transform_2(n1, n2, s):
    """Map the unit interval s to the middle subdomain [n1, n2]."""
    return (n2 - n1) * s + n1


def transform_3(n2, s):
    """Map the unit interval s to the third subdomain [n2, B]."""
    return (B - n2) * s + n2


def pde_residual(net_params, x, t):
    """Compute the Burgers residual dt u + dx (u^2 / 2)."""
    dt_u = jax.grad(lambda tau: solution_net(net_params, x, tau))(t)
    dx_flux = jax.grad(lambda y: flux(solution_net(net_params, y, t)))(x)
    return dt_u + dx_flux


def losses(params, data, weights):
    """Assemble the total loss from PDE, Rankine-Hugoniot, and initial-condition terms."""
    pde_s = data["pde_s"]
    pde_t = data["pde_t"]
    rh_t = data["rh_t"]
    ic_s = data["ic_s"]

    # Evaluate interface positions at PDE sample times.
    n1_pde = jax.vmap(lambda tt: line1(params, tt))(pde_t)
    n2_pde = jax.vmap(lambda tt: line2(params, tt))(pde_t)
    x1 = transform_1(n1_pde, pde_s)
    x2 = transform_2(n1_pde, n2_pde, pde_s)
    x3 = transform_3(n2_pde, pde_s)

    # PDE residuals on the three moving subdomains.
    r1 = jax.vmap(lambda x, t: pde_residual(params["N1"], x, t))(x1, pde_t)
    r2 = jax.vmap(lambda x, t: pde_residual(params["N2"], x, t))(x2, pde_t)
    r3 = jax.vmap(lambda x, t: pde_residual(params["N3"], x, t))(x3, pde_t)
    loss_pde_1 = jnp.mean(r1**2)
    loss_pde_2 = jnp.mean(r2**2)
    loss_pde_3 = jnp.mean(r3**2)
    loss_pde = loss_pde_1 + loss_pde_2 + loss_pde_3

    # Rankine-Hugoniot losses across the two moving lines.
    def rh1_residual(t):
        x = line1(params, t)
        speed = jax.grad(lambda tau: line1(params, tau))(t)
        u_left = solution_net(params["N1"], x, t)
        u_right = solution_net(params["N2"], x, t)
        return speed * (u_right - u_left) - (flux(u_right) - flux(u_left))

    def rh2_residual(t):
        x = line2(params, t)
        speed = jax.grad(lambda tau: line2(params, tau))(t)
        u_left = solution_net(params["N2"], x, t)
        u_right = solution_net(params["N3"], x, t)
        return speed * (u_right - u_left) - (flux(u_right) - flux(u_left))

    rh1 = jax.vmap(rh1_residual)(rh_t)
    rh2 = jax.vmap(rh2_residual)(rh_t)
    loss_rh_1 = jnp.mean(rh1**2)
    loss_rh_2 = jnp.mean(rh2**2)
    loss_rh = loss_rh_1 + loss_rh_2

    # Initial condition residuals at t=0 for each subdomain.
    x10 = transform_1(N1_0, ic_s)
    x20 = transform_2(N1_0, N2_0, ic_s)
    x30 = transform_3(N2_0, ic_s)
    pred1 = jax.vmap(lambda x: solution_net(params["N1"], x, 0.0))(x10)
    pred2 = jax.vmap(lambda x: solution_net(params["N2"], x, 0.0))(x20)
    pred3 = jax.vmap(lambda x: solution_net(params["N3"], x, 0.0))(x30)
    loss_ic_1 = jnp.mean((pred1 - u0(x10)) ** 2)
    loss_ic_2 = jnp.mean((pred2 - u0(x20)) ** 2)
    loss_ic_3 = jnp.mean((pred3 - u0(x30)) ** 2)
    loss_ic = loss_ic_1 + loss_ic_2 + loss_ic_3

    total = (
        weights["lambda_pde"] * loss_pde
        + weights["mu_rh"] * loss_rh
        + weights["kappa_ic"] * loss_ic
    )
    parts = {
        "loss": total,
        "pde": loss_pde,
        "pde_1": loss_pde_1,
        "pde_2": loss_pde_2,
        "pde_3": loss_pde_3,
        "rh": loss_rh,
        "rh_1": loss_rh_1,
        "rh_2": loss_rh_2,
        "ic": loss_ic,
        "ic_1": loss_ic_1,
        "ic_2": loss_ic_2,
        "ic_3": loss_ic_3,
    }
    return total, parts


def make_train_step(optimizer, weights):
    """Build a JIT-compiled training step for a single optimization update."""
    @jax.jit
    def train_step(params, opt_state, data):
        (loss_value, parts), grads = jax.value_and_grad(losses, has_aux=True)(
            params, data, weights
        )
        updates, opt_state_new = optimizer.update(grads, opt_state, params)
        params_new = optax.apply_updates(params, updates)
        return params_new, opt_state_new, loss_value, parts

    return train_step


def flatten_params(params):
    """Convert JAX model parameters into NumPy arrays for saving."""
    flat = {}
    for name, layers in params.items():
        for i, (w, b) in enumerate(layers):
            flat[f"{name}_w_{i}"] = np.asarray(w)
            flat[f"{name}_b_{i}"] = np.asarray(b)
    return flat


def save_loss_history(path, history):
    """Write the collected training loss history to a CSV file."""
    fieldnames = [
        "epoch",
        "loss",
        "pde",
        "pde_1",
        "pde_2",
        "pde_3",
        "rh",
        "rh_1",
        "rh_2",
        "ic",
        "ic_1",
        "ic_2",
        "ic_3",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def evaluate_lines(params, t_values):
    """Compute the learned line positions n1(t) and n2(t) on a time grid."""
    t_jax = jnp.asarray(t_values)
    n1_values = jax.vmap(lambda tt: line1(params, tt))(t_jax)
    n2_values = jax.vmap(lambda tt: line2(params, tt))(t_jax)
    return np.asarray(n1_values), np.asarray(n2_values)


def diagnostics(params, t_final):
    """Return a short summary of line locations at beginning, middle, and end times."""
    t_values = np.array([0.0, 0.5 * t_final, t_final])
    n1_values, n2_values = evaluate_lines(params, t_values)
    return ", ".join(
        f"t={tt:.3f}: n1={x1:.5f}, n2={x2:.5f}"
        for tt, x1, x2 in zip(t_values, n1_values, n2_values)
    )


def parse_args():
    """Parse command-line arguments for the experiment run."""
    parser = argparse.ArgumentParser(description="NDNN Experiment 4 shock generation")
    parser.add_argument("--epochs", type=int, default=50000)
    parser.add_argument("--n-pde", type=int, default=900)
    parser.add_argument("--n-rh", type=int, default=900)
    parser.add_argument("--n-ic", type=int, default=900)
    parser.add_argument("--hidden-layers", type=int, default=1)
    parser.add_argument("--neurons", type=int, default=30)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--t-final", type=float, default=0.6)
    parser.add_argument("--lambda-pde", type=float, default=0.5)
    parser.add_argument("--mu-rh", type=float, default=0.5)
    parser.add_argument("--kappa-ic", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--outdir", type=str, default="outputs/experiment4/local")
    return parser.parse_args()


def main():
    """Run the full Experiment 4 training and save outputs."""
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    weights = {
        "lambda_pde": args.lambda_pde,
        "mu_rh": args.mu_rh,
        "kappa_ic": args.kappa_ic,
    }

    params = init_params(args.seed, args.hidden_layers, args.neurons)
    data = make_training_points(args.seed + 2024, args.t_final, args.n_pde, args.n_rh, args.n_ic)
    optimizer = optax.adam(args.lr)
    opt_state = optimizer.init(params)
    train_step = make_train_step(optimizer, weights)

    history = []
    print(f"Writing Experiment 4 outputs to {args.outdir}")
    print(
        "Training with "
        f"epochs={args.epochs}, n_pde={args.n_pde}, n_rh={args.n_rh}, "
        f"n_ic={args.n_ic}, hidden_layers={args.hidden_layers}, "
        f"neurons={args.neurons}, lr={args.lr}, T={args.t_final}, seed={args.seed}"
    )

    for epoch in range(args.epochs + 1):
        params, opt_state, _, parts = train_step(params, opt_state, data)

        if epoch % args.log_every == 0 or epoch == args.epochs:
            row = {"epoch": epoch}
            row.update({key: float(value) for key, value in parts.items()})
            history.append(row)
            print(
                f"epoch {epoch:7d} | loss={row['loss']:.6e} | "
                f"pde={row['pde']:.6e} | rh={row['rh']:.6e} | "
                f"ic={row['ic']:.6e} | {diagnostics(params, args.t_final)}"
            )

    save_loss_history(os.path.join(args.outdir, "loss_history.csv"), history)

    np.savez(os.path.join(args.outdir, "model_params.npz"), **flatten_params(params))
    t_line = np.linspace(0.0, args.t_final, 400)
    n1_values, n2_values = evaluate_lines(params, t_line)
    np.savez(
        os.path.join(args.outdir, "line_data.npz"),
        t=t_line,
        n1=n1_values,
        n2=n2_values,
    )

    metadata = {
        "a": A,
        "b": B,
        "n1_0": N1_0,
        "n2_0": N2_0,
        "t_final": args.t_final,
        "hidden_layers": args.hidden_layers,
        "neurons": args.neurons,
        "epochs": args.epochs,
        "n_pde": args.n_pde,
        "n_rh": args.n_rh,
        "n_ic": args.n_ic,
        "lr": args.lr,
        "seed": args.seed,
        "weights": weights,
    }
    with open(os.path.join(args.outdir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Final output path: {args.outdir}")


if __name__ == "__main__":
    main()
