"""Deterministic (alpha, k) linear instability-band scan for the fractional CH paper.

Reuses the single-mode deterministic setup of supplement_experiments.py's
dispersion_alpha() on the 2D periodic grid, extended to a grid of fractional
orders alpha in [1,2] and Fourier wavenumbers k in [1,12].  No random numbers
are used and no existing script, CSV or figure is modified.

For each (alpha, k) the continuous linear growth rate is
    sigma(k; alpha) = k^2 - eps^2 k^(2+2*alpha),
and k_critical(alpha) = eps^(-1/alpha) is the neutral wavenumber.  A small
single-mode datum (amplitude 1e-4) is evolved with the unforced second-order
convex-splitting scheme; the measured growth rate is
    sigma_numeric = log(amp(T)/amp(0)) / T_evol.
The evolution horizon T is capped so that exp(sigma_theory * T) stays within
[e^-0.5, e^0.5], keeping the amplitude in the linear regime for strongly
damped high-k modes; T_target, tau and nsteps are recorded per row.

Usage: python3 instability_band_experiments.py
Outputs: results/instability_band.csv
         figures/instability_band.png  (also copied to code/figures/)
"""

from __future__ import annotations

import csv
import math
import os
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fractional_ch import Grid, evolve

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
ROOT_FIGURES = HERE.parent / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

EPS = 0.1
N = 64
AMPLITUDE = 1e-4
ALPHAS = (1.0, 1.25, 1.5, 1.75, 2.0)
KS = tuple(range(1, 13))
NSTEPS = 20
T_CAP = 0.2
AMP_EXP_CAP = 0.5


def run_case(grid: Grid, X: np.ndarray, alpha: float, k: int) -> dict:
    sigma_th = k * k - EPS ** 2 * k ** (2.0 + 2.0 * alpha)
    k_critical = EPS ** (-1.0 / alpha)
    t_target = min(T_CAP, AMP_EXP_CAP / abs(sigma_th))
    tau = t_target / NSTEPS
    nsteps = int(round(t_target / tau))
    t_evol = nsteps * tau         # evolve() advances phi1 (at tau) to phi_{nsteps} at t=nsteps*tau
    mode = np.sin(k * X)
    phi0 = AMPLITUDE * mode
    phi1 = phi0 * (1.0 + sigma_th * tau)
    t0 = time.perf_counter()
    phi, info = evolve(grid, phi0, phi1, t_target, tau, EPS, alpha)
    elapsed = time.perf_counter() - t0
    amp = 2.0 * float(np.mean(phi * mode))
    sigma_num = math.log(amp / AMPLITUDE) / t_evol
    return {
        "alpha": alpha,
        "k": k,
        "eps": EPS,
        "k_critical": k_critical,
        "sigma_theory": sigma_th,
        "sigma_numeric": sigma_num,
        "sigma_error": sigma_num - sigma_th,
        "T_target": t_target,
        "T_evol": t_evol,
        "tau": tau,
        "nsteps": info["nsteps"],
        "final_amplitude": amp,
        "max_picard_iter": info["max_iter"],
        "wall_seconds": elapsed,
    }


def make_plot(rows: list[dict]) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.dpi": 600,
        "savefig.dpi": 600,
        "savefig.bbox": "standard",
        "pdf.fonttype": 42,
        "axes.grid": False,
    })
    grid = np.zeros((len(ALPHAS), len(KS)))
    for r in rows:
        grid[ALPHAS.index(r["alpha"]), KS.index(r["k"])] = r["sigma_numeric"]

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    vmax = 20.0
    im = ax.imshow(np.clip(grid, -vmax, vmax), aspect="auto", cmap="RdBu_r",
                   vmin=-vmax, vmax=vmax, origin="lower",
                   extent=(0.5, len(KS) + 0.5, ALPHAS[0] - 0.1, ALPHAS[-1] + 0.1))
    ax.contour(np.arange(1, len(KS) + 1), ALPHAS, grid, levels=[0.0],
               colors="k", linewidths=1.2)
    a_curve = np.linspace(ALPHAS[0], ALPHAS[-1], 200)
    ax.plot(EPS ** (-1.0 / a_curve), a_curve, color="0.15", linestyle="--",
            linewidth=1.2, label=r"$k_c=\varepsilon^{-1/\alpha}$")

    # Overlay the three-seed late-time structure-factor peaks (t=5) from the
    # existing deterministic summary CSV (read-only) as a theory-to-morphology
    # bridge: markers show mean k_cont(5), error bars show the seed range.
    summary = RESULTS / "morphology_seed_summary.csv"
    if summary.exists():
        with summary.open(newline="", encoding="utf-8") as fh:
            for s in csv.DictReader(fh):
                if abs(float(s["t"]) - 5.0) > 1e-12:
                    continue
                a = float(s["alpha"])
                if a not in ALPHAS:
                    continue
                km = float(s["k_mean"])
                ax.errorbar(km, a, xerr=[[km - float(s["k_min"])],
                                         [float(s["k_max"]) - km]],
                            fmt="o", color="0.05", markersize=3.6,
                            capsize=2.0, elinewidth=0.9,
                            label="3-seed $k_{\\rm cont}(5)$" if a == ALPHAS[0] else None)

    ax.set_xticks(KS)
    ax.set_yticks(ALPHAS)
    ax.set_xlabel(r"Wavenumber $k$")
    ax.set_ylabel(r"Fractional order $\alpha$")
    cbar = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02)
    cbar.set_label(r"$\sigma_{\rm num}(k;\alpha)$ (clipped to $[-20,20]$)")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    fig.tight_layout(pad=0.4)
    for dest in (FIGURES / "instability_band.png", ROOT_FIGURES / "instability_band.png"):
        fig.savefig(dest)
        print(f"  wrote {dest}")
    plt.close(fig)


def main() -> None:
    grid = Grid(N=N, dim=2)
    x = grid.h * np.arange(grid.N)
    X, _ = np.meshgrid(x, x, indexing="ij")
    rows = []
    for alpha in ALPHAS:
        for k in KS:
            r = run_case(grid, X, alpha, k)
            rows.append(r)
            print(f"alpha={alpha:.2f} k={k:2d}: sigma_th={r['sigma_theory']:12.5f} "
                  f"sigma_num={r['sigma_numeric']:12.5f} "
                  f"err={r['sigma_error']:+.3e} T={r['T_evol']:.4g} "
                  f"it={r['max_picard_iter']} ({r['wall_seconds']:.3f}s)")
    path = RESULTS / "instability_band.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")
    make_plot(rows)
    # Verify the two PNG copies are byte-identical.
    a = (FIGURES / "instability_band.png").read_bytes()
    b = (ROOT_FIGURES / "instability_band.png").read_bytes()
    assert a == b, "PNG copies differ"
    print("PNG copies identical")


if __name__ == "__main__":
    main()
