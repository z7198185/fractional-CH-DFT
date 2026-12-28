"""
Run the standard numerical experiments for the fractional Cahn-Hilliard paper.

Usage:  python3 run_all.py
Output: results/*.csv                     (raw data)
        results/EXPERIMENT_METADATA.md    (software, seed, solver settings)
        figures/*.{png,pdf}               (publication figures, 600 dpi)
        figures/energy_stability.svg      (legacy pure-SVG plot)
"""

from __future__ import annotations

import csv
import datetime
import os
import platform
import sys
import time

import numpy as np

from fractional_ch import (Grid, manufactured_exact, make_forcing,
                           make_forcing_exact, evolve, first_order_step,
                           modified_energy)
import plot_results

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(FIGURES, exist_ok=True)

EPS = 0.1
ALPHA = 1.5
T_FINAL = 0.1


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"  wrote {path}")


def write_metadata():
    """Write a record of software, seed and solver settings."""
    import matplotlib

    path = os.path.join(RESULTS, "EXPERIMENT_METADATA.md")
    stamp = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    lines = [
        "# Experiment metadata",
        "",
        f"- Generated: {stamp}",
        f"- Python: {platform.python_version()}",
        f"- Platform: {platform.platform()}",
        f"- NumPy: {np.__version__}",
        f"- Matplotlib: {matplotlib.__version__}",
        f"- Domain: Omega = (0, 2*pi)^2, periodic",
        f"- Interface width eps: {EPS}",
        f"- Final time T: {T_FINAL}",
        f"- Temporal-test grid: N = 128, alpha = {ALPHA}",
        f"- Spatial-test grids: N = 16, 32, 64, 128; tau = {0.1 / 1024:g}",
        f"- Energy-test grid: N = 64; taus = 0.05, 0.01, 0.001",
        f"- Energy-test random seed: 20261204",
        f"- Fixed-point tolerance: 1e-11; maximum iterations: 60",
        f"- Startup level phi^1: manufactured_exact(grid, tau) for convergence tests",
        f"- Startup level phi^1: first_order_step for the energy test",
        "- Temporal forcing: discrete Fourier symbol lambda_k^alpha",
        "- Spatial forcing: continuous Fourier symbol |2*pi*k/L|^2",
        "",
        "All numerical values in results/*.csv are produced by fractional_ch.py;",
        "no table entries are hard-coded.",
        "",
    ]
    # Append rather than overwrite so manually documented experiments and
    # reproducibility notes in EXPERIMENT_METADATA.md are preserved on reruns.
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    with open(path, "a" if exists else "w", encoding="utf-8") as fh:
        if exists:
            fh.write("\n---\n\n")
        fh.write("\n".join(lines))
    print(f"  wrote {path}")


def rate(errors):
    """Convergence rates from successive errors."""
    out = []
    for a, b in zip(errors, errors[1:]):
        out.append(np.log(a / b) / np.log(2.0) if a > 0 and b > 0 else float("nan"))
    return out


def temporal_test():
    """Test 1: temporal convergence, N=128 fixed."""
    print("Test 1: temporal convergence")
    N = 128
    grid = Grid(N, dim=2)
    # Discrete forcing: manufactured solution satisfies the semi-discrete
    # equations exactly, so only temporal error is measured.
    forcing = make_forcing(grid, EPS, ALPHA)
    # Start at tau = T/2 (two steps), so every case actually advances.
    taus = [0.1 / 2**k for k in range(1, 6)]
    exact = manufactured_exact(grid, T_FINAL)
    rows, errs, herrs = [], [], []
    for tau in taus:
        phi0 = manufactured_exact(grid, 0.0)
        phi1 = manufactured_exact(grid, tau)   # (A3): phi^1 = phi_e(tau)+O(tau^2)
        t0 = time.time()
        phi, info = evolve(grid, phi0, phi1, T_FINAL, tau, EPS, ALPHA, forcing)
        cpu = time.time() - t0
        err = grid.l2(phi - exact)
        herr = grid.l2(grid.discrete_frac(phi - exact, ALPHA / 2.0))
        errs.append(err)
        herrs.append(herr)
        rows.append([tau, err, herr, info["max_iter"], round(cpu, 3)])
        print(f"  tau={tau:.6f}  l2={err:.4e}  H={herr:.4e}  "
              f"maxit={info['max_iter']}  cpu={cpu:.2f}s")
    rates = rate(errs)
    hrates = rate(herrs)
    for i, r in enumerate(rows):
        r.append("" if i == 0 else f"{rates[i-1]:.3f}")
        r.append("" if i == 0 else f"{hrates[i-1]:.3f}")
    write_csv(os.path.join(RESULTS, "temporal_convergence.csv"),
              ["tau", "l2_error", "H_alpha2_error", "max_fixed_point_iter",
               "cpu_s", "rate", "H_rate"], rows)
    return rows


def spatial_test():
    """Test 2: spatial convergence, tau tiny so temporal error negligible."""
    print("Test 2: spatial convergence")
    tau = 0.1 / 1024          # tau^2 ~ 1e-8
    Ns = [16, 32, 64, 128]
    rows, errs = [], []
    for N in Ns:
        grid = Grid(N, dim=2)
        # Exact-symbol forcing exposes the spatial operator error.
        forcing = make_forcing_exact(grid, EPS, ALPHA)
        phi0 = manufactured_exact(grid, 0.0)
        phi1 = manufactured_exact(grid, tau)
        t0 = time.time()
        phi, info = evolve(grid, phi0, phi1, T_FINAL, tau, EPS, ALPHA, forcing)
        cpu = time.time() - t0
        err = grid.l2(phi - manufactured_exact(grid, T_FINAL))
        errs.append(err)
        rows.append([N, grid.h, err, info["max_iter"], round(cpu, 3)])
        print(f"  N={N:4d}  err={err:.4e}  maxit={info['max_iter']}  cpu={cpu:.2f}s")
    rates = rate(errs)
    for r, rr in zip(rows, [None] + rates):
        r.append("" if rr is None else f"{rr:.3f}")
    write_csv(os.path.join(RESULTS, "spatial_convergence.csv"),
              ["N", "h", "l2_error", "max_fixed_point_iter", "cpu_s", "rate"], rows)
    return rows


def energy_test():
    """Test 3: modified energy dissipation for several time steps."""
    print("Test 3: energy stability")
    N = 64
    grid = Grid(N, dim=2)
    rng = np.random.default_rng(20261204)
    phi0 = rng.uniform(-0.1, 0.1, grid.shape)
    phi0 -= np.mean(phi0)                        # zero mean
    rows, series = [], {}
    # tau = T would give only one stored level and no evolution step.
    for tau in [0.05, 0.01, 0.001]:
        phi1 = first_order_step(grid, phi0, tau, EPS, ALPHA)
        t0 = time.time()
        phi, info = evolve(grid, phi0, phi1, T_FINAL, tau, EPS, ALPHA,
                           forcing=None, record_energy=True)
        cpu = time.time() - t0
        hist = info["energy"]
        e0, e1 = hist[0][1], hist[-1][1]
        monotone = all(b[1] <= a[1] + 1e-12 for a, b in zip(hist, hist[1:]))
        rows.append([tau, e0, e1, e1 <= e0, monotone, info["nsteps"],
                     info["max_iter"], round(cpu, 3)])
        series[tau] = hist
        print(f"  tau={tau}  E0={e0:.6f}  E_end={e1:.6f}  monotone={monotone}")
    write_csv(os.path.join(RESULTS, "energy_stability.csv"),
              ["tau", "E0", "E_final", "decreased", "monotone", "nsteps",
               "max_fixed_point_iter", "cpu_s"], rows)

    hist_rows = []
    for tau, hist in series.items():
        for n, (tval, eval_) in enumerate(hist):
            hist_rows.append([tau, n, tval, eval_])
    write_csv(os.path.join(RESULTS, "energy_history.csv"),
              ["tau", "n", "time", "modified_energy"], hist_rows)
    return series


def alpha_test():
    """Test 4: effect of fractional order alpha."""
    print("Test 4: fractional order effect")
    grid = Grid(64, dim=2)
    rows = []
    for alpha in [1.0, 1.25, 1.5, 1.75]:
        forcing = make_forcing(grid, EPS, alpha)
        tau = 0.1 / 64
        phi0 = manufactured_exact(grid, 0.0)
        phi1 = manufactured_exact(grid, tau)
        phi, info = evolve(grid, phi0, phi1, T_FINAL, tau, EPS, alpha, forcing)
        err = grid.l2(phi - manufactured_exact(grid, T_FINAL))
        rows.append([alpha, err, info["max_iter"]])
        print(f"  alpha={alpha}  err={err:.4e}")
    write_csv(os.path.join(RESULTS, "alpha_effect.csv"),
              ["alpha", "l2_error", "max_fixed_point_iter"], rows)
    return rows


def svg_line_plot(series, path, title, xlabel, ylabel, logy=False):
    """Minimal pure-SVG line plot (no external dependencies)."""
    W, H, PAD = 680, 420, 60
    allx = [p[0] for s in series.values() for p in s]
    ally = [p[1] for s in series.values() for p in s]
    xmin, xmax = min(allx), max(allx)
    ymin, ymax = min(ally), max(ally)
    if ymax == ymin:
        ymax = ymin + 1e-12
    if logy:
        ly = [np.log10(v) for v in ally]
        lomin, lomax = min(ly), max(ly)
        if lomax == lomin:
            lomax = lomin + 1
        ymap = lambda v: (np.log10(v) - lomin) / (lomax - lomin)
        tickvals = [10**lomin, 10**((lomin + lomax) / 2), 10**lomax]
    else:
        ymap = lambda v: (v - ymin) / (ymax - ymin)
        tickvals = [ymin, (ymin + ymax) / 2, ymax]
    xmap = lambda v: (v - xmin) / (xmax - xmin + 1e-30)

    def X(v): return PAD + xmap(v) * (W - 2 * PAD)
    def Y(v): return H - PAD - ymap(v) * (H - 2 * PAD)

    colors = ["#2563eb", "#dc2626", "#059669", "#d97706"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="white"/>',
        f'<text x="{W/2}" y="28" text-anchor="middle" font-size="17" fill="#111827">{title}</text>',
        f'<text x="{W/2}" y="{H-16}" text-anchor="middle" font-size="13" fill="#374151">{xlabel}</text>',
        f'<text x="16" y="{H/2}" transform="rotate(-90 16 {H/2})" text-anchor="middle" font-size="13" fill="#374151">{ylabel}</text>',
    ]
    # axes
    parts.append(f'<line x1="{PAD}" y1="{H-PAD}" x2="{W-PAD}" y2="{H-PAD}" stroke="#9ca3af"/>')
    parts.append(f'<line x1="{PAD}" y1="{PAD}" x2="{PAD}" y2="{H-PAD}" stroke="#9ca3af"/>')
    for tv in tickvals:
        parts.append(f'<line x1="{PAD-4}" y1="{Y(tv):.1f}" x2="{W-PAD}" y2="{Y(tv):.1f}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{PAD-8}" y="{Y(tv)+4:.1f}" text-anchor="end" font-size="11" fill="#6b7280">{tv:.3g}</text>')
    for i, (label, pts) in enumerate(series.items()):
        c = colors[i % len(colors)]
        d = " ".join(f'{("M" if j==0 else "L")}{X(px):.1f},{Y(py):.1f}' for j, (px, py) in enumerate(pts))
        parts.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="2"/>')
        parts.append(f'<text x="{W-PAD-130}" y="{PAD+18*i}" font-size="12" fill="{c}">{label}</text>')
    parts.append("</svg>")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))
    print(f"  wrote {path}")


if __name__ == "__main__":
    print("=" * 60)
    print("Fractional Cahn-Hilliard numerical experiments")
    print(f"eps={EPS}, alpha={ALPHA}, L=2pi, T={T_FINAL}")
    print("=" * 60)
    temporal_test()
    spatial_test()
    energy = energy_test()
    alpha_test()
    svg_line_plot(energy, os.path.join(FIGURES, "energy_stability.svg"),
                  "Modified energy dissipation", "time", "modified energy E^m")
    write_metadata()
    plot_results.main()
    print("Done.")
