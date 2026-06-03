"""Plot Experiment 4 outputs in the style of Lorin & Novruzi Figures 7 and 8."""

import argparse
import json
import os
from typing import Dict, List, Tuple

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


Params = List[Tuple[jnp.ndarray, jnp.ndarray]]
ModelParams = Dict[str, Params]


def flux_np(u):
    return 0.5 * u**2


def u0_np(x):
    return np.where(x < 1.5, 0.75 - np.tanh(2.0 * x), -0.5)


def mlp_apply(params, inputs):
    z = inputs
    for w, b in params[:-1]:
        z = jnp.tanh(z @ w + b)
    w, b = params[-1]
    return z @ w + b


def solution_net(params, x, t):
    return mlp_apply(params, jnp.stack([x, t])).squeeze()


def raw_line_net(params, t):
    return mlp_apply(params, jnp.array([t])).squeeze()


def line_position(params, x0, t):
    return x0 + t * raw_line_net(params, t)


def load_params(path, hidden_layers):
    data = np.load(path)
    params = {}
    for name in ["N1", "N2", "N3", "n1", "n2"]:
        layers = []
        for i in range(hidden_layers + 1):
            layers.append((jnp.asarray(data[f"{name}_w_{i}"]), jnp.asarray(data[f"{name}_b_{i}"])))
        params[name] = layers
    return params


def evaluate_lines(params, t, n1_0, n2_0):
    t_jax = jnp.asarray(t)
    n1 = jax.vmap(lambda tt: line_position(params["n1"], n1_0, tt))(t_jax)
    n2 = jax.vmap(lambda tt: line_position(params["n2"], n2_0, tt))(t_jax)
    return np.asarray(n1), np.asarray(n2)


def evaluate_solution_grid(params, x, t, n1, n2):
    x_jax = jnp.asarray(x)

    def eval_time(tt, x1, x2):
        u1 = jax.vmap(lambda xx: solution_net(params["N1"], xx, tt))(x_jax)
        u2 = jax.vmap(lambda xx: solution_net(params["N2"], xx, tt))(x_jax)
        u3 = jax.vmap(lambda xx: solution_net(params["N3"], xx, tt))(x_jax)
        return jnp.where(x_jax < x1, u1, jnp.where(x_jax < x2, u2, u3))

    u = jax.vmap(eval_time)(jnp.asarray(t), jnp.asarray(n1), jnp.asarray(n2))
    return np.asarray(u)


def evaluate_line_values(params, t, n1, n2):
    t_jax = jnp.asarray(t)
    n1_jax = jnp.asarray(n1)
    n2_jax = jnp.asarray(n2)

    u1_left = jax.vmap(lambda x, tt: solution_net(params["N1"], x, tt))(n1_jax, t_jax)
    u1_right = jax.vmap(lambda x, tt: solution_net(params["N2"], x, tt))(n1_jax, t_jax)
    u2_left = jax.vmap(lambda x, tt: solution_net(params["N2"], x, tt))(n2_jax, t_jax)
    u2_right = jax.vmap(lambda x, tt: solution_net(params["N3"], x, tt))(n2_jax, t_jax)

    return (
        np.asarray(u1_left),
        np.asarray(u1_right),
        np.asarray(u2_left),
        np.asarray(u2_right),
    )


def plot_loss(loss_df, outdir):
    plt.figure(figsize=(5.5, 4.0))
    plt.semilogy(
        loss_df["epoch"],
        loss_df["loss"],
        "o-",
        markersize=4,
        linewidth=1.5,
        markerfacecolor="none",
    )
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.grid(True, which="both", linewidth=0.4, alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "fig7_loss.png"), dpi=220)
    plt.close()


def plot_spacetime(x, t, u, n1, n2, outdir):
    extent = [x.min(), x.max(), t.min(), t.max()]
    plt.figure(figsize=(6.0, 4.2))
    plt.imshow(u, origin="lower", aspect="auto", extent=extent, cmap="viridis")
    plt.plot(n1, t, "w-", linewidth=1.6)
    plt.plot(n2, t, "w-", linewidth=1.6)
    plt.xlabel("x")
    plt.ylabel("t")
    plt.colorbar(label="u")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "fig7_spacetime.png"), dpi=220)
    plt.close()


def plot_fig7_combined(loss_df, x, t, u, n1, n2, outdir):
    extent = [x.min(), x.max(), t.min(), t.max()]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    axes[0].semilogy(
        loss_df["epoch"],
        loss_df["loss"],
        "o-",
        markersize=4,
        linewidth=1.5,
        markerfacecolor="none",
    )
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].grid(True, which="both", linewidth=0.4, alpha=0.35)
    im = axes[1].imshow(u, origin="lower", aspect="auto", extent=extent, cmap="viridis")
    axes[1].plot(n1, t, "w-", linewidth=1.5)
    axes[1].plot(n2, t, "w-", linewidth=1.5)
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("t")
    fig.colorbar(im, ax=axes[1], label="u")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig7_combined.png"), dpi=220)
    plt.close(fig)


def plot_solution_final(x, u_initial, u_final, t_final, outdir):
    plt.figure(figsize=(6.0, 4.0))
    plt.plot(x, u_initial, "k--", linewidth=1.5, label="t = 0")
    plt.plot(x, u_final, "o-", markersize=3.5, linewidth=1.2, markerfacecolor="none", label=f"t = {t_final:g}")
    plt.xlabel("x")
    plt.ylabel("u")
    plt.legend()
    plt.grid(True, linewidth=0.4, alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "fig8_solution_final.png"), dpi=220)
    plt.close()


def plot_lines(t, n1, n2, outdir):
    plt.figure(figsize=(5.8, 4.0))
    plt.plot(t, n1, "o-", markersize=3.5, linewidth=1.2, markerfacecolor="none", label="n1")
    plt.plot(t, n2, "s-", markersize=3.5, linewidth=1.2, markerfacecolor="none", label="n2")
    plt.xlabel("t")
    plt.ylabel("x")
    plt.legend()
    plt.grid(True, linewidth=0.4, alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "fig8_discontinuity_lines.png"), dpi=220)
    plt.close()


def plot_flux_jump(t, jump1, jump2, outdir):
    plt.figure(figsize=(5.8, 4.0))
    plt.plot(t, jump1, "o-", markersize=3.5, linewidth=1.2, markerfacecolor="none", label="jump at n1")
    plt.plot(t, jump2, "s-", markersize=3.5, linewidth=1.2, markerfacecolor="none", label="jump at n2")
    plt.xlabel("t")
    plt.ylabel("flux jump")
    plt.legend()
    plt.grid(True, linewidth=0.4, alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "fig8_flux_jump.png"), dpi=220)
    plt.close()


def plot_fig8_combined(x, u_initial, u_final, t, n1, n2, jump1, jump2, t_final, outdir):
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.0))
    axes[0].plot(x, u_initial, "k--", linewidth=1.5, label="t = 0")
    axes[0].plot(x, u_final, "o-", markersize=3.2, linewidth=1.2, markerfacecolor="none", label=f"t = {t_final:g}")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("u")
    axes[0].legend()
    axes[1].plot(t, n1, "o-", markersize=3.2, linewidth=1.2, markerfacecolor="none", label="n1")
    axes[1].plot(t, n2, "s-", markersize=3.2, linewidth=1.2, markerfacecolor="none", label="n2")
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("x")
    axes[1].legend()
    axes[2].plot(t, jump1, "o-", markersize=3.2, linewidth=1.2, markerfacecolor="none", label="jump at n1")
    axes[2].plot(t, jump2, "s-", markersize=3.2, linewidth=1.2, markerfacecolor="none", label="jump at n2")
    axes[2].set_xlabel("t")
    axes[2].set_ylabel("flux jump")
    axes[2].legend()
    for ax in axes:
        ax.grid(True, linewidth=0.4, alpha=0.35)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig8_combined.png"), dpi=220)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Plot NDNN Experiment 4 outputs")
    parser.add_argument("--indir", required=True, help="Directory containing model_params.npz")
    parser.add_argument("--outdir", default=None, help="Figure output directory; defaults to --indir")
    parser.add_argument("--nx", type=int, default=500)
    parser.add_argument("--nt", type=int, default=350)
    return parser.parse_args()


def main():
    args = parse_args()
    indir = args.indir
    outdir = args.outdir or indir
    os.makedirs(outdir, exist_ok=True)

    with open(os.path.join(indir, "metadata.json")) as f:
        metadata = json.load(f)
    params = load_params(os.path.join(indir, "model_params.npz"), metadata["hidden_layers"])

    x = np.linspace(metadata["a"], metadata["b"], args.nx)
    t = np.linspace(0.0, metadata["t_final"], args.nt)
    n1, n2 = evaluate_lines(params, t, metadata["n1_0"], metadata["n2_0"])
    u = evaluate_solution_grid(params, x, t, n1, n2)

    u1_left, u1_right, u2_left, u2_right = evaluate_line_values(params, t, n1, n2)
    raw_jump1 = flux_np(u1_right) - flux_np(u1_left)
    raw_jump2 = flux_np(u2_right) - flux_np(u2_left)

    # The paper's Figure 8 plots the flux jump with the opposite visual sign
    # from the right-minus-left convention used in the RH residual. Use
    # left-minus-right for the displayed figure so the generated-shock jump at
    # n1 rises upward, while preserving the raw convention in plot_data.npz.
    jump1 = -raw_jump1
    jump2 = -raw_jump2

    np.savez(
        os.path.join(outdir, "plot_data.npz"),
        x=x,
        t=t,
        u=u,
        n1=n1,
        n2=n2,
        u_initial=u0_np(x),
        u_final=u[-1],
        jump1=jump1,
        jump2=jump2,
        raw_jump1_right_minus_left=raw_jump1,
        raw_jump2_right_minus_left=raw_jump2,
        plotted_jump_convention="left_minus_right_flux",
    )

    loss_df = pd.read_csv(os.path.join(indir, "loss_history.csv"))
    plot_loss(loss_df, outdir)
    plot_spacetime(x, t, u, n1, n2, outdir)
    plot_fig7_combined(loss_df, x, t, u, n1, n2, outdir)
    plot_solution_final(x, u0_np(x), u[-1], metadata["t_final"], outdir)
    plot_lines(t, n1, n2, outdir)
    plot_flux_jump(t, jump1, jump2, outdir)
    plot_fig8_combined(x, u0_np(x), u[-1], t, n1, n2, jump1, jump2, metadata["t_final"], outdir)

    print(f"Saved Experiment 4 figures to {outdir}")


if __name__ == "__main__":
    main()
