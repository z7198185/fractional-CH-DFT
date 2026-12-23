"""Quantify the missing term in the attempted l2 error estimate.

The l2 test of the error equation produces the cross term
    <A^{(alpha+1)/2} delta^2 e, A^{(alpha+1)/2} e^{m+1/2}>,
which does not telescope by the Guo et al. identity.  This script measures
its size and the observed l2 convergence rate for smooth manufactured data.
"""

from __future__ import annotations

import csv
import os

import numpy as np

from fractional_ch import (Grid, _solve_step, make_forcing,
                           manufactured_exact)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

EPS = 0.1
ALPHA = 1.5
T_FINAL = 0.1


def run_case(N, tau):
    grid = Grid(N, dim=2)
    forcing = make_forcing(grid, EPS, ALPHA)
    nsteps = int(round(T_FINAL / tau))
    phi_m1 = manufactured_exact(grid, 0.0)
    phi_m = manufactured_exact(grid, tau)
    errs = [phi_m1 - manufactured_exact(grid, 0.0),
            phi_m - manufactured_exact(grid, tau)]
    max_delta2_strong = 0.0
    for m in range(1, nsteps):
        f = forcing((m + 0.5) * tau, None)
        f -= np.mean(f)
        fhat = __import__("fractional_ch").FFT(f)
        phi_new, _ = _solve_step(grid, phi_m, phi_m1, tau, EPS, ALPHA, fhat)
        phi_m1, phi_m = phi_m, phi_new
        errs.append(phi_m - manufactured_exact(grid, (m + 1) * tau))

    strong = [grid.discrete_frac(e, (ALPHA + 1.0) / 2.0) for e in errs]
    s_m1 = np.zeros_like(strong[0])
    for j in range(1, len(strong)):
        d2 = strong[j] - 2.0 * strong[j - 1] + s_m1
        max_delta2_strong = max(max_delta2_strong, grid.l2(d2))
        s_m1 = strong[j - 1]
    l2_final = grid.l2(errs[-1])
    return l2_final, max_delta2_strong


def main():
    rows = []
    for N in (64, 128):
        previous = None
        for tau in (0.05, 0.025, 0.0125, 0.00625):
            l2_err, a5 = run_case(N, tau)
            rate = "" if previous is None else f"{np.log(previous/l2_err)/np.log(2.0):.3f}"
            rows.append([N, tau, l2_err, rate, a5])
            previous = l2_err
    path = os.path.join(RESULTS, "ell2_route.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["N", "tau", "l2_error", "rate", "max_delta2_strong"])
        w.writerows(rows)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
