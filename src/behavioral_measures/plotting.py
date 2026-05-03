from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
cache_root = ROOT / ".cache"
mpl_root = ROOT / ".mplconfig"
cache_root.mkdir(parents=True, exist_ok=True)
mpl_root.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(cache_root))
os.environ.setdefault("MPLCONFIGDIR", str(mpl_root))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .moments import sort_boundary


plt.rcParams.update(
    {
        "text.usetex": False,
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
    }
)


def save_pdf_and_png(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")


def plot_scalar_sos(study: dict) -> plt.Figure:
    figure, axis = plt.subplots(1, 1, figsize=(3.3, 2.8), dpi=300)
    samples = study["sample_points"]
    axis.scatter(
        samples[:, 0],
        samples[:, 1],
        s=9,
        c="gray",
        alpha=0.4,
        linewidths=0,
        zorder=1,
        label="True trajectories",
    )
    true_boundary = study["true_boundary"]
    axis.plot(
        true_boundary[:, 0],
        true_boundary[:, 1],
        "k-",
        linewidth=1.0,
        zorder=2,
        label="True boundary",
    )

    line_styles = {1: ":", 2: "--", 3: "-"}
    line_widths = {1: 1.0, 2: 1.0, 3: 1.5}
    labels = {
        1: r"$\mathcal{M}_{\mathcal{B}}^{(1)}$",
        2: r"$\mathcal{M}_{\mathcal{B}}^{(2)}$",
        3: r"$\mathcal{M}_{\mathcal{B}}^{(3)}$",
    }

    for order in [1, 2, 3]:
        boundary = study["boundary_curves"][order]
        if len(boundary) >= 3:
            boundary = sort_boundary(boundary)
            axis.plot(
                boundary[:, 0],
                boundary[:, 1],
                linestyle=line_styles[order],
                color="tab:blue",
                linewidth=line_widths[order],
                zorder=6 - order,
                label=labels[order],
            )

    axis.set_xlabel(r"$\mathbb{E}[x_t u_t]$")
    axis.set_ylabel(r"$\mathbb{E}[x_{t+1}]$")
    axis.grid(True, linewidth=0.35, alpha=0.45)
    axis.legend(loc="upper right", framealpha=0.85, handlelength=1.5)
    figure.tight_layout(pad=0.3)
    return figure


def plot_lti_validation(study: dict) -> plt.Figure:
    figure, axes = plt.subplots(1, 2, figsize=(6.7, 2.45), dpi=300)

    axes[0].hist(
        np.log10(np.maximum(study["trajectory_residuals"], 1e-18)),
        bins=16,
        color="tab:green",
        alpha=0.85,
    )
    axes[0].set_xlabel(r"$\log_{10}\|w - H_L(w^d)g\|_2$")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Validation trajectory residuals")
    axes[0].grid(True, axis="y", linewidth=0.35, alpha=0.45)

    singular_values = np.asarray(study["singular_values"], dtype=float)
    k = np.arange(1, len(singular_values) + 1)
    axes[1].semilogy(
        k,
        singular_values,
        "-o",
        color="tab:purple",
        markersize=3.2,
        linewidth=1.2,
    )
    axes[1].axvline(
        study["rank"],
        color="black",
        linestyle="--",
        linewidth=0.9,
        label=f"rank = {study['rank']}",
    )
    axes[1].set_xlabel("Singular-value index")
    axes[1].set_ylabel("Singular value")
    axes[1].set_title("Hankel spectrum")
    axes[1].grid(True, linewidth=0.35, alpha=0.45)
    axes[1].legend(loc="best", framealpha=0.85)

    figure.tight_layout(pad=0.4)
    return figure
