"""Three-dimensional validation experiments for the fractional CH scheme.

Reproducible outputs (all values recomputed):
  results/three_d_spatial.csv
  results/three_d_alpha.csv
  results/three_d_energy.csv

The 3D manufactured solution is sin(x) cos(y) cos(z) exp(-t).
"""

from __future__ import annotations

import csv
import os
import platform
import sys

import numpy as np

from fractional_ch import (FFT, Grid, energy, evolve, first_order_step,
                           make_forcing, make_forcing_exact,
                           manufactured_exact)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

EPS = 0.1
T_FINAL = 0.1


def write_csv(name, header, rows):
    path = os.path.join(RESULTS, name)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"  wrote {path}")


def rate(errors, hs):
    """Observed order from consecutive non-dyadic refinements."""
    return ["" if i == 0
            else f"{np.log(errors[i-1]/errors[i])/np.log(hs[i-1]/hs[i]):.3f}"
            for i in range(len(errors))]


def spatial_convergence():
    print("3D Test A: spatial convergence (alpha=1.6)")
    alpha = 1.6
    tau = 0.1 / 256
    rows = []
    for N in (8, 16, 32):
        grid = Grid(N, dim=3)
        forcing = make_forcing_exact(grid, EPS, alpha)
        phi0 = manufactured_exact(grid, 0.0)
        phi1 = manufactured_exact(grid, tau)
        phi, _ = evolve(grid, phi0, phi1, T_FINAL, tau, EPS, alpha, forcing)
        err = grid.l2(phi - manufactured_exact(grid, T_FINAL))
        rows.append([N, grid.h, err])
    rs = rate([r[2] for r in rows], [r[1] for r in rows])
    for r, rval in zip(rows, rs):
        r.append(rval)
    write_csv("three_d_spatial.csv", ["N", "h", "l2_error", "rate"], rows)


def alpha_comparison():
    print("3D Test B: alpha comparison at fixed resolution")
    N, tau = 16, 0.1 / 256
    rows = []
    for alpha in (1.4, 1.5, 1.6, 1.8):
        grid = Grid(N, dim=3)
        forcing = make_forcing(grid, EPS, alpha)
        phi0 = manufactured_exact(grid, 0.0)
        phi1 = manufactured_exact(grid, tau)
        phi, info = evolve(grid, phi0, phi1, T_FINAL, tau, EPS, alpha, forcing)
        err = grid.l2(phi - manufactured_exact(grid, T_FINAL))
        rows.append([alpha, err, info["max_iter"],
                     alpha > 1.5, "yes" if alpha > 1.5 else "no"])
    write_csv("three_d_alpha.csv",
              ["alpha", "l2_error", "max_picard_iter",
               "theory_applicable_d3", "scheme_ran"], rows)


def smooth_energy():
    print("3D Test C: smooth-data energy and mass conservation")
    N, alpha, tau, T = 16, 1.6, 0.05, 2.0
    grid = Grid(N, dim=3)
    x = grid.h * np.arange(grid.N)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    phi0 = 0.3 * np.sin(X) * np.cos(Y) * np.cos(Z)
    phi0 -= np.mean(phi0)
    phi1 = first_order_step(grid, phi0, tau, EPS, alpha)
    mass0 = grid.integral(phi1)
    e0 = energy(grid, phi1, EPS, alpha)
    phi, info = evolve(grid, phi0, phi1, T, tau, EPS, alpha,
                       record_energy=True)
    hist = info["energy"]
    violations = sum(hist[i+1][1] > hist[i][1] + 1e-12
                     for i in range(len(hist)-1))
    write_csv("three_d_energy.csv",
              ["quantity", "value"],
              [["alpha", alpha], ["N", N], ["tau", tau], ["T", T],
               ["Eh_start", e0],
               ["Eh_final", energy(grid, phi, EPS, alpha)],
               ["modified_energy_start", hist[0][1]],
               ["modified_energy_final", hist[-1][1]],
               ["modified_energy_violations", violations],
               ["max_picard_iter", info["max_iter"]],
               ["mass_error", abs(grid.integral(phi) - mass0)]])


def main():
    print("Python", sys.version.split()[0], "NumPy", np.__version__,
          platform.platform())
    spatial_convergence()
    alpha_comparison()
    smooth_energy()
    print("3D experiments done.")


if __name__ == "__main__":
    main()
