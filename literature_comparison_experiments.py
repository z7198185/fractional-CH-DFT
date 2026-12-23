"""Quantitative comparison with the weaker literature family and with alpha=1.

Two checks are produced:
  * dispersion relation for alpha=0.75 (literature family s in (1/2,1))
    versus alpha=1, 1.5, 1.75 (present strong family);
  * classical-endpoint manufactured convergence at alpha=1.
"""

from __future__ import annotations

import csv
import os

import numpy as np

from fractional_ch import (Grid, evolve, make_forcing, manufactured_exact)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

EPS = 0.1


def write_csv(name, header, rows):
    path = os.path.join(RESULTS, name)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"  wrote {path}")


def dispersion():
    print("Literature comparison A: dispersion and instability band")
    grid = Grid(64, dim=2)
    x = grid.h * np.arange(grid.N)
    X, _ = np.meshgrid(x, x, indexing="ij")
    k_mode, A, tau, T = 4, 1e-4, 1e-3, 0.2
    rows = []
    for alpha in (0.75, 1.0, 1.5, 1.75):
        phi0 = A * np.sin(k_mode * X)
        phi1 = phi0 * (1.0 + (k_mode**2
                              - EPS**2 * k_mode ** (2 + 2 * alpha)) * tau)
        phi, _ = evolve(grid, phi0, phi1, T, tau, EPS, alpha)
        amp = 2.0 * np.mean(phi * np.sin(k_mode * X))
        sigma_num = np.log(amp / A) / T
        sigma_th = k_mode**2 - EPS**2 * k_mode ** (2 + 2 * alpha)
        k_c = EPS ** (-1.0 / alpha)
        rows.append([alpha, k_c, sigma_th, sigma_num, amp])
    write_csv("literature_comparison.csv",
              ["alpha", "k_critical", "sigma_theory_k4",
               "sigma_numeric_k4", "final_amplitude"], rows)


def classical_endpoint():
    print("Literature comparison B: alpha=1 classical endpoint")
    grid = Grid(128, dim=2)
    alpha, T = 1.0, 0.1
    rows = []
    prev = None
    for tau in (0.05, 0.025, 0.0125, 0.00625):
        forcing = make_forcing(grid, EPS, alpha)
        phi0 = manufactured_exact(grid, 0.0)
        phi1 = manufactured_exact(grid, tau)
        phi, info = evolve(grid, phi0, phi1, T, tau, EPS, alpha, forcing,
                           solver="newton")
        err = grid.l2(phi - manufactured_exact(grid, T))
        rate = "" if prev is None else f"{np.log(prev/err)/np.log(2.0):.3f}"
        rows.append([tau, err, rate, info["max_iter"]])
        prev = err
    write_csv("classical_endpoint.csv",
              ["tau", "l2_error", "rate", "max_newton_iter"], rows)


def main():
    dispersion()
    classical_endpoint()
    print("Literature comparison experiments done.")


if __name__ == "__main__":
    main()
