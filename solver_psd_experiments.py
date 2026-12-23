"""Robustness comparison: Picard with damping fallback vs preconditioned steepest descent."""

from __future__ import annotations

import csv
import os

import numpy as np

from fractional_ch import Grid, energy, evolve, first_order_step

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

EPS = 0.1
ALPHA = 1.5
N = 64
T_FINAL = 1.0
SEED = 20261204


def write_csv(name, header, rows):
    path = os.path.join(RESULTS, name)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"  wrote {path}")


def main():
    rng = np.random.default_rng(SEED)
    base = rng.uniform(-1.0, 1.0, (N, N))
    base -= np.mean(base)
    rows = []
    for amplitude in (0.1, 0.6, 1.0):
        phi0 = amplitude * base
        for tau in (0.05, 0.1, 0.2, 0.5):
            # Naive startup deliberately stresses the nonlinear solver.
            phi1 = phi0.copy()
            for solver in ("picard", "psd", "newton"):
                try:
                    phi, info = evolve(Grid(N, dim=2), phi0, phi1, T_FINAL,
                                       tau, EPS, ALPHA, solver=solver)
                    ok = True
                    its = info["max_iter"]
                    e_end = energy(Grid(N, dim=2), phi, EPS, ALPHA)
                except RuntimeError:
                    ok = False
                    its = 60
                    e_end = float("nan")
                rows.append([amplitude, tau, solver, ok, its, e_end])
    write_csv("solver_psd_comparison.csv",
              ["amplitude", "tau", "solver", "converged",
               "max_iter", "final_energy"], rows)

    # PSD with a standard first-order startup and long time integration.
    grid = Grid(N, dim=2)
    phi0 = 0.6 * base
    tau, T = 0.05, 10.0
    phi1 = first_order_step(grid, phi0, tau, EPS, ALPHA)
    phi, info = evolve(grid, phi0, phi1, T, tau, EPS, ALPHA,
                       record_energy=True, solver="newton")
    hist = info["energy"]
    violations = sum(hist[i+1][1] > hist[i][1] + 1e-12
                     for i in range(len(hist) - 1))
    write_csv("solver_psd_longrun.csv",
              ["quantity", "value"],
              [["amplitude", 0.6], ["tau", tau], ["T", T],
               ["modified_energy_start", hist[0][1]],
               ["modified_energy_final", hist[-1][1]],
               ["modified_energy_violations", violations],
               ["max_newton_iter", info["max_iter"]],
               ["mass_error", abs(grid.integral(phi) - grid.integral(phi0))]])
    print("PSD solver experiments done.")


if __name__ == "__main__":
    main()
