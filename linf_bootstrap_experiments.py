"""Monitor the maximum discrete L-infinity norm over time for different grids,
time steps and fractional orders (Test 14 of the manuscript)."""

from __future__ import annotations

import csv
import os

import numpy as np

from fractional_ch import (Grid, _newton_cg_solve_step, energy,
                           first_order_step, modified_energy)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

EPS = 0.1
T_FINAL = 1.0
SEED = 20261204


def write_csv(name, header, rows):
    path = os.path.join(RESULTS, name)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"  wrote {path}")


def run_case(N, tau, alpha, amplitude):
    grid = Grid(N, dim=2)
    rng = np.random.default_rng(SEED)
    base = rng.uniform(-1.0, 1.0, grid.shape)
    base -= np.mean(base)
    phi0 = amplitude * base
    phi1 = first_order_step(grid, phi0, tau, EPS, alpha)
    phi_m1, phi_m = phi0.copy(), phi1.copy()
    max_linf = max(float(np.max(np.abs(phi0))), float(np.max(np.abs(phi1))))
    hist = [modified_energy(grid, phi_m, phi_m1, EPS, alpha)]
    nsteps = int(round(T_FINAL / tau))
    for m in range(1, nsteps):
        zero = np.zeros(grid.shape, dtype=complex)
        phi_new, _ = _newton_cg_solve_step(grid, phi_m, phi_m1, tau, EPS,
                                           alpha, zero)
        phi_m1, phi_m = phi_m, phi_new
        max_linf = max(max_linf, float(np.max(np.abs(phi_m))))
        hist.append(modified_energy(grid, phi_m, phi_m1, EPS, alpha))
    violations = sum(hist[i+1] > hist[i] + 1e-12 for i in range(len(hist)-1))
    return (float(np.max(np.abs(phi0))), max_linf,
            abs(grid.integral(phi_m) - grid.integral(phi0)), violations)


def main():
    rows = []
    for alpha in (1.2, 1.5, 1.8):
        for N in (32, 64):
            for tau in (0.05, 0.01):
                init, max_linf, mass_err, viol = run_case(N, tau, alpha, 0.8)
                rows.append([alpha, N, tau, init, max_linf,
                             max_linf / init, mass_err, viol])
    write_csv("linf_bootstrap.csv",
              ["alpha", "N", "tau", "initial_linf", "max_linf",
               "ratio", "mass_error", "energy_violations"], rows)
    print("L-infinity bootstrap diagnostics done.")


if __name__ == "__main__":
    main()
