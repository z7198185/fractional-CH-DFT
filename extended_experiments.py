#!/usr/bin/env python3
"""Additional experiments: symbol comparison, modified-energy weight, wall clock
and phase-field morphology."""

from __future__ import annotations

import csv
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Match the typography and export convention used by plot_results.py so that
# all five submitted figures share the same serif font and standard bbox.
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": False,
    "savefig.dpi": 600,
    "savefig.bbox": "standard",
    "pdf.fonttype": 42,
})

from fractional_ch import (
    FFT,
    Grid,
    _newton_cg_solve_step,
    _solve_step,
    energy,
    evolve,
    first_order_step,
    manufactured_exact,
    make_forcing,
    make_forcing_exact,
    modified_energy,
)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
SEED = 20261204
EPS = 0.1
ALPHA = 1.5


def write_csv(name: str, fieldnames: list[str], rows: list[dict]) -> None:
    path = RESULTS / name
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path}")


def zero_mean_random(grid: Grid, amplitude: float, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    phi = rng.uniform(-amplitude, amplitude, grid.shape)
    return phi - np.mean(phi)


def symbol_comparison() -> None:
    rows = []
    tau = 0.1 / 256
    T = 0.1
    for N in (16, 32, 64, 128):
        grid = Grid(N=N, dim=2)
        phi_exact = manufactured_exact(grid, T)
        for label, forcing in (
            ("discrete_symbol", make_forcing(grid, EPS, ALPHA)),
            ("exact_symbol", make_forcing_exact(grid, EPS, ALPHA)),
        ):
            phi0 = manufactured_exact(grid, 0.0)
            phi1 = first_order_step(grid, phi0, tau, EPS, ALPHA, forcing=forcing)
            t0 = time.perf_counter()
            phi, info = evolve(grid, phi0, phi1, T, tau, EPS, ALPHA,
                               forcing=forcing, solver="newton")
            cpu = time.perf_counter() - t0
            rows.append({
                "N": N,
                "symbol": label,
                "l2_error": grid.l2(phi - phi_exact),
                "cpu_s": cpu,
                "max_newton_iter": info["max_iter"],
                "nsteps": info["nsteps"],
                "tau": tau,
            })
    write_csv("symbol_comparison.csv",
              ["N", "symbol", "l2_error", "cpu_s", "max_newton_iter",
               "nsteps", "tau"], rows)


def modified_energy_weight() -> None:
    rows = []
    N = 64
    grid = Grid(N=N, dim=2)
    for tau in (0.05, 0.02, 0.01):
        T = 1.0
        nsteps = int(round(T / tau))
        phi0 = zero_mean_random(grid, 0.1)
        for weight in (0.75, 0.5):
            phi_m1 = phi0.copy()
            phi_m = first_order_step(grid, phi0, tau, EPS, ALPHA)
            e0 = modified_energy(grid, phi_m, phi_m1, EPS, ALPHA)
            eh_prev = energy(grid, phi_m, EPS, ALPHA)
            em_prev = e0
            eh_increases = 0
            em_increases = 0
            max_iter = 0
            for _ in range(1, nsteps):
                phi_new, its = _solve_step(grid, phi_m, phi_m1, tau, EPS, ALPHA,
                                           np.zeros((N, N), dtype=complex),
                                           weight=weight)
                max_iter = max(max_iter, its)
                phi_m1, phi_m = phi_m, phi_new
                eh = energy(grid, phi_m, EPS, ALPHA)
                em = modified_energy(grid, phi_m, phi_m1, EPS, ALPHA)
                if eh > eh_prev + 1e-10:
                    eh_increases += 1
                if em > em_prev + 1e-10:
                    em_increases += 1
                eh_prev, em_prev = eh, em
            rows.append({
                "tau": tau,
                "weight": weight,
                "Eh_start": eh_prev,
                "Eh_final": eh_prev,
                "Eh_increases": eh_increases,
                "E_mod_start": e0,
                "E_mod_final": em_prev,
                "E_mod_increases": em_increases,
                "max_iter": max_iter,
            })
    write_csv("modified_energy_weight.csv",
              ["tau", "weight", "Eh_start", "Eh_final", "Eh_increases",
               "E_mod_start", "E_mod_final", "E_mod_increases", "max_iter"], rows)


def wall_clock() -> None:
    rows = []
    tau = 0.01
    for dim, Ns in ((2, (64, 128, 256)), (3, (16, 32, 64))):
        for N in Ns:
            grid = Grid(N=N, dim=dim)
            phi0 = zero_mean_random(grid, 0.1)
            phi1 = first_order_step(grid, phi0, tau, EPS, ALPHA)
            fhat = np.zeros(grid.shape, dtype=complex)
            # warm-up
            _solve_step(grid, phi1, phi0, tau, EPS, ALPHA, fhat)
            times = []
            iters = []
            for _ in range(5):
                t0 = time.perf_counter()
                _, its = _solve_step(grid, phi1, phi0, tau, EPS, ALPHA, fhat)
                times.append(time.perf_counter() - t0)
                iters.append(its)
            rows.append({
                "dim": dim,
                "N": N,
                "tau": tau,
                "mean_cpu_s_per_step": float(np.mean(times)),
                "std_cpu_s_per_step": float(np.std(times)),
                "mean_picard_iter": float(np.mean(iters)),
            })
    write_csv("wall_clock.csv",
              ["dim", "N", "tau", "mean_cpu_s_per_step",
               "std_cpu_s_per_step", "mean_picard_iter"], rows)


def radial_structure_factor(grid: Grid, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    kval = 2.0 * np.pi * np.fft.fftfreq(grid.N, d=grid.h)
    axes = np.meshgrid(*[np.rint(k).astype(int) for k in
                         [2.0 * np.pi * np.fft.fftfreq(grid.N, d=grid.h)] * 2],
                       indexing="ij")
    radius = np.sqrt(axes[0] ** 2 + axes[1] ** 2).astype(int)
    power = np.abs(FFT(phi)) ** 2 / (grid.N ** 4)
    bins = np.bincount(radius.ravel(), weights=power.ravel())
    counts = np.bincount(radius.ravel())
    k = np.nonzero(counts)[0]
    return k, bins[k] / counts[k]


def parabolic_peak(k: np.ndarray, s: np.ndarray) -> float:
    nonzero = np.where(k > 0)[0]
    idx = nonzero[int(np.argmax(s[nonzero]))]
    if idx <= 0 or idx >= len(s) - 1:
        return float(k[idx])
    y0, y1, y2 = np.log(np.maximum(s[idx - 1:idx + 2], 1e-300))
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-300:
        return float(k[idx])
    delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
    return float(k[idx] + delta)


def morphology() -> None:
    N = 256
    eps = 0.1
    tau = 0.05
    T = 5.0
    seeds = (20261204, 20261205, 20261206)
    nsteps = int(round(T / tau))
    save_steps = {0: 0.0, int(1.0 / tau): 1.0,
                  int(2.0 / tau): 2.0, nsteps: T}
    grid = Grid(N=N, dim=2)
    rows = []
    all_rows = []
    snapshots = []
    for seed in seeds:
        seed_rows = []
        for alpha in (1.0, 1.25, 1.5, 1.75):
            phi0 = zero_mean_random(grid, 0.1, seed=seed)
            phi1 = first_order_step(grid, phi0, tau, eps, alpha)
            phi_m1, phi_m = phi0.copy(), phi1.copy()
            fhat = np.zeros(grid.shape, dtype=complex)
            states = {0.0: phi0.copy()}
            for step in range(nsteps):
                try:
                    phi_new, _ = _solve_step(grid, phi_m, phi_m1, tau, eps,
                                             alpha, fhat)
                except RuntimeError:
                    phi_new, _ = _newton_cg_solve_step(
                        grid, phi_m, phi_m1, tau, eps, alpha, fhat,
                        tol=1e-8, maxit=12, cg_maxit=30)
                phi_m1, phi_m = phi_m, phi_new
                if step + 1 in save_steps:
                    states[save_steps[step + 1]] = phi_m.copy()
            states[T] = phi_m.copy()
            for t, phi in states.items():
                k, s = radial_structure_factor(grid, phi)
                nonzero = k > 0
                k_peak = float(k[nonzero][np.argmax(s[nonzero])])
                k_cont = parabolic_peak(k, s)
                ell_char = 2.0 * np.pi / k_cont
                record = {
                    "alpha": alpha,
                    "t": t,
                    "k_peak": k_peak,
                    "k_cont": k_cont,
                    "ell_char": ell_char,
                    "S_max": float(np.max(s[nonzero])),
                }
                seed_rows.append(record)
                all_rows.append({
                    "alpha": alpha, "t": t, "seed": seed,
                    "k_cont": k_cont, "ell_char": ell_char,
                })
            if seed == seeds[0]:
                snapshots.append((alpha, states))
            print(f"seed={seed} alpha={alpha}: max|phi|={np.max(np.abs(phi_m)):.4f}")
        if seed == seeds[0]:
            rows = seed_rows

    write_csv("morphology_coarsening.csv",
              ["alpha", "t", "k_peak", "k_cont", "ell_char", "S_max"], rows)
    # The t=0 state is uncorrelated noise; a structure-factor peak is not
    # defined there and parabolic_peak returns seed-dependent artefacts.
    seed_rows = [r for r in all_rows if float(r["t"]) > 0.0]
    write_csv("morphology_seed_robustness.csv",
              ["alpha", "t", "seed", "k_cont", "ell_char"], seed_rows)

    grouped: dict[tuple[float, float], list[dict]] = {}
    for r in seed_rows:
        grouped.setdefault((float(r["alpha"]), float(r["t"])), []).append(r)
    summary = []
    for (alpha, t), group in sorted(grouped.items()):
        ks = [float(r["k_cont"]) for r in group]
        ls = [float(r["ell_char"]) for r in group]
        summary.append({
            "alpha": alpha, "t": t,
            "k_mean": sum(ks) / len(ks),
            "k_min": min(ks), "k_max": max(ks),
            "ell_mean": sum(ls) / len(ls),
            "ell_min": min(ls), "ell_max": max(ls),
        })
    write_csv("morphology_seed_summary.csv",
              ["alpha", "t", "k_mean", "k_min", "k_max",
               "ell_mean", "ell_min", "ell_max"], summary)

    times = [0.0, 1.0, 2.0, 5.0]
    fig, axes = plt.subplots(4, 4, figsize=(6.0, 6.0))
    for row, (alpha, states) in enumerate(snapshots):
        for col, t in enumerate(times):
            ax = axes[row, col]
            im = ax.imshow(states[t], cmap="RdBu_r", vmin=-1, vmax=1,
                           origin="lower")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"({chr(97 + col)}) $t={t:g}$", fontsize=10, pad=2)
            if col == 0:
                ax.set_ylabel(rf"$\alpha={alpha:g}$", fontsize=10)
    fig.subplots_adjust(left=0.08, right=0.84, bottom=0.06, top=0.94,
                        wspace=0.05, hspace=0.08)
    cbar_ax = fig.add_axes([0.86, 0.15, 0.018, 0.70])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label(r"$\phi$", fontsize=10, labelpad=6)
    cbar.ax.tick_params(labelsize=9)
    for ext in ("png", "pdf"):
        path = FIGURES / f"morphology_snapshots.{ext}"
        fig.savefig(path)
        print(f"Wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    symbol_comparison()
    modified_energy_weight()
    wall_clock()
    morphology()
