"""Main-norm convergence diagnostic for the fractional Cahn-Hilliard paper.

The convergence theorem (Theorem 1, thm:convergence) is stated in the discrete
seminorms H^{alpha+1} and a time integral of H^{2 alpha+2}.  The production
convergence tables (Tests 1-2) report l^2 and H^alpha_h errors from the
continuous-symbol forcing.  This script records the two main seminorms of the
theorem on the same manufactured-solution test so that the measured rates can
be compared directly with the theorem's left-hand side.

Usage: python main_norm_experiments.py
Output: results/main_norm_convergence.csv
"""

from __future__ import annotations

import csv
import os
import time

import numpy as np

from fractional_ch import Grid, evolve, make_forcing, manufactured_exact

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

EPS = 0.1
T_FINAL = 0.1
N = 64
TAUS = [0.02, 0.01, 0.005, 0.0025]
ALPHAS = [1.25, 1.5, 1.75]


def seminorm(grid: Grid, u: np.ndarray, s: float) -> float:
    """Discrete H^s seminorm |u|_{H^s_h} = ||(-Delta_h)^{s/2} u||_{l2}."""
    return grid.l2(np.real(np.fft.ifftn(grid.lam ** (s / 2.0) * np.fft.fftn(u))))


def main() -> None:
    rows = []
    for alpha in ALPHAS:
        grid = Grid(N=N, dim=2)
        forcing = make_forcing(grid, EPS, alpha)
        prev = {}
        for tau in TAUS:
            phi0 = manufactured_exact(grid, 0.0)
            phi1 = manufactured_exact(grid, tau)  # exact trace, as in Test 1
            t0 = time.time()
            phi, info = evolve(grid, phi0, phi1, T=T_FINAL, tau=tau,
                               eps=EPS, alpha=alpha, forcing=forcing)
            elapsed = time.time() - t0
            e = phi - manufactured_exact(grid, T_FINAL)
            e_l2 = grid.l2(e)
            e_h1 = seminorm(grid, e, alpha + 1.0)
            e_h2 = seminorm(grid, e, 2.0 * alpha + 2.0)
            for label, val in (("l2", e_l2), ("H_alpha_plus_1", e_h1),
                               ("H_2alpha_plus_2", e_h2)):
                key = (alpha, label)
                rate = (np.log(prev[key] / val) / np.log(2.0)) if key in prev else ""
                prev[key] = val
                rows.append({
                    "alpha": alpha, "tau": tau, "norm": label,
                    "error": val, "rate": rate,
                    "max_picard_iter": info["max_iter"],
                    "wall_seconds": elapsed,
                })
            print(f"alpha={alpha} tau={tau}: l2={e_l2:.3e} "
                  f"H^(a+1)={e_h1:.3e} H^(2a+2)={e_h2:.3e} "
                  f"it={info['max_iter']} ({elapsed:.2f}s)")

    path = os.path.join(RESULTS, "main_norm_convergence.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
