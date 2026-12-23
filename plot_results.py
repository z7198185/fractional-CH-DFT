"""Generate publication-ready figures from the CSV files produced by run_all.py.

Requires numpy and matplotlib:
    python3 plot_results.py

Outputs (in figures/):
    temporal_convergence.png / .pdf
    spatial_convergence.png / .pdf
    energy_stability.png / .pdf
    alpha_effect.png / .pdf
"""

from __future__ import annotations

import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")
os.makedirs(FIGURES, exist_ok=True)

DPI = 600
FIGSIZE = (3.5, 2.7)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.labelsize": 11,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "axes.grid": False,
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "savefig.bbox": "standard",
    "pdf.fonttype": 42,
})


def read_csv(name: str) -> list[dict[str, str]]:
    with open(os.path.join(RESULTS, name), newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save(fig, stem: str) -> None:
    fig.tight_layout(pad=0.5)
    for ext in ("png", "pdf"):
        path = os.path.join(FIGURES, f"{stem}.{ext}")
        fig.savefig(path)
        print(f"  wrote {path}")
    plt.close(fig)


def slope2_reference(ax, x, y, label: str = "slope 2") -> None:
    """Draw a second-order reference line anchored at the final data point."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    c = y[-1] / x[-1] ** 2
    ax.loglog(x, c * x**2, color="0.45", linestyle="--", linewidth=1.0,
              label=label)


def temporal_convergence() -> None:
    rows = read_csv("temporal_convergence.csv")
    tau = np.array([float(r["tau"]) for r in rows])
    l2 = np.array([float(r["l2_error"]) for r in rows])
    h1 = np.array([float(r["H_alpha2_error"]) for r in rows])

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.loglog(tau, l2, "o-", color="#2563eb", label=r"$l^2$ error")
    ax.loglog(tau, h1, "s-", color="#dc2626",
              label=r"$H^\alpha_h$ error")
    slope2_reference(ax, tau, l2)
    ax.set_xticks([0.005, 0.01, 0.02, 0.05])
    ax.set_xticklabels(["0.005", "0.01", "0.02", "0.05"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel(r"time step $\tau$")
    ax.set_ylabel("error")
    ax.legend(frameon=False)
    save(fig, "temporal_convergence")


def spatial_convergence() -> None:
    rows = read_csv("spatial_convergence.csv")
    h = np.array([float(r["h"]) for r in rows])
    err = np.array([float(r["l2_error"]) for r in rows])

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.loglog(h, err, "o-", color="#059669", label=r"$l^2$ error")
    slope2_reference(ax, h, err)
    ax.set_xticks([0.05, 0.1, 0.2, 0.4])
    ax.set_xticklabels(["0.05", "0.1", "0.2", "0.4"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel(r"mesh size $h$")
    ax.set_ylabel("error")
    ax.legend(frameon=False)
    save(fig, "spatial_convergence")


def energy_stability() -> None:
    rows = read_csv("energy_history.csv")
    by_tau: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for r in rows:
        by_tau[r["tau"]].append((float(r["time"]), float(r["modified_energy"])))

    fig, ax = plt.subplots(figsize=FIGSIZE)
    colors = ["#2563eb", "#dc2626", "#059669", "#d97706"]
    for i, (tau, pts) in enumerate(sorted(by_tau.items(), key=lambda kv: float(kv[0]), reverse=True)):
        pts = sorted(pts)
        tt = np.array([p[0] for p in pts])
        ee = np.array([p[1] for p in pts])
        ax.plot(tt, ee, marker="o", markersize=2.5, linewidth=1.2,
                color=colors[i % len(colors)], label=rf"$\tau={float(tau):g}$")
    ax.set_xlabel("time")
    ax.set_ylabel(r"$\mathcal{E}^m+|\Omega|/4$")
    ax.legend(frameon=False)
    save(fig, "energy_stability")


def alpha_effect() -> None:
    rows = read_csv("alpha_effect.csv")
    alpha = np.array([float(r["alpha"]) for r in rows])
    err = np.array([float(r["l2_error"]) for r in rows])

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.semilogy(alpha, err, "o-", color="#7c3aed")
    ax.set_xlabel(r"fractional order $\alpha$")
    ax.set_ylabel(r"$l^2$ error")
    save(fig, "alpha_effect")


def main() -> None:
    print("Generating publication figures")
    temporal_convergence()
    spatial_convergence()
    energy_stability()
    alpha_effect()
    print("Done.")


if __name__ == "__main__":
    main()
