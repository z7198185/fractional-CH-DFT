"""Unforced 3D main-seminorm self-convergence diagnostic (deterministic).

Theorem \ref{thm:convergence} in the paper is stated for the unforced equation
and controls, in the discrete seminorms of the scheme,

  max_m ||A^{(alpha+1)/2} e^m||_{l2}^2
  + eps^2 * tau * sum_{n=0}^{M-1} ||A^{alpha+1} e^{n+1}||_{l2}^2 <= C(tau^4+h^{2p}),

with A = -Delta_h.  Existing convergence experiments (Tests 1, 1b, 2, 12) are
forced manufactured-solution tests, and Test 12 in 3D reports only the l2
seminorm.  This script supplies the closest feasible *unforced* 3D diagnostic
of the theorem's left-hand side: because no nontrivial closed-form unforced
solution exists, a fine-step reference trajectory (tau_ref, deterministic,
same grid) is used as the reference, and the error e^m = phi_tau^m - phi_ref^m
is measured on common time levels against that reference (reference-solution
self-convergence, not an exact-solution verification).  The coarse startup
phi^1 is taken from the same reference trajectory at t=tau, so startup error
is O(tau_ref^2) << O(tau^2).  The refined diagnostic uses tau_ref=tau_min/16
and both N=16 and N=32 spatial grids.

No random numbers are used; no existing script, CSV or figure is modified.

Usage: python3 three_d_unforced_norm_experiments.py
Output: results/three_d_unforced_norm.csv
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from fractional_ch import (Grid, _solve_step, energy, first_order_step,
                           modified_energy)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

EPS = 0.1
GRIDS = (16, 32)
DIM = 3
T_FINAL = 0.1
ALPHAS = (1.6, 1.75, 1.9)
TAUS = (0.02, 0.01, 0.005, 0.0025)
TAU_REF = 0.00015625  # = tau_min / 16
TOL = 1e-11
MAXIT = 60


def initial_data(grid: Grid) -> np.ndarray:
    """Deterministic smooth zero-mean 3D datum (same form as Test 12 energy run)."""
    x = grid.h * np.arange(grid.N)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    phi0 = 0.3 * np.sin(X) * np.cos(Y) * np.cos(Z)
    return phi0 - np.mean(phi0)


def trajectory(grid: Grid, phi0: np.ndarray, phi1: np.ndarray, alpha: float,
               nsteps: int, tau: float) -> tuple[list[np.ndarray], int]:
    """Unforced evolution returning ([phi^0, phi^1, ..., phi^nsteps], max_iter)."""
    phi_m1, phi_m = phi0.copy(), phi1.copy()
    states = [phi0.copy(), phi1.copy()]
    fhat = np.zeros(grid.shape, dtype=complex)
    max_iter = 0
    for _ in range(1, nsteps):
        phi_new, its = _solve_step(grid, phi_m, phi_m1, tau, EPS, alpha, fhat,
                                   tol=TOL, maxit=MAXIT)
        max_iter = max(max_iter, its)
        states.append(phi_new)
        phi_m1, phi_m = phi_m, phi_new
    return states, max_iter


def seminorm(grid: Grid, u: np.ndarray, s: float) -> float:
    """||(-Delta_h)^{s/2} u||_{l2}."""
    return grid.l2(grid.discrete_frac(u, s / 2.0))


def main() -> None:
    n_ref = int(round(T_FINAL / TAU_REF))
    rows = []
    for grid_n in GRIDS:
        grid = Grid(N=grid_n, dim=DIM)
        print(f"=== N={grid_n}, tau_ref={TAU_REF:g} (n_ref={n_ref}) ===")
        for alpha in ALPHAS:
            phi0 = initial_data(grid)
            phi_ref1 = first_order_step(grid, phi0, TAU_REF, EPS, alpha)
            t0 = time.perf_counter()
            ref, _ = trajectory(grid, phi0, phi_ref1, alpha, n_ref, TAU_REF)
            ref_time = time.perf_counter() - t0
            print(f"alpha={alpha:.2f}: reference nsteps={n_ref} "
                  f"({ref_time:.2f}s)")
            prev = {}
            for tau in TAUS:
                stride = int(round(tau / TAU_REF))
                nsteps = int(round(T_FINAL / tau))
                assert stride * nsteps == n_ref
                coeff = stride
                t0 = time.perf_counter()
                states, max_picard = trajectory(grid, phi0, ref[coeff], alpha,
                                                nsteps, tau)
                elapsed = time.perf_counter() - t0
                h1_sq_terms = []
                h2_sq_terms = []
                l2_terms = []
                mass_err = 0.0
                for m in range(1, nsteps + 1):
                    e = states[m] - ref[m * stride]
                    n1 = seminorm(grid, e, alpha + 1.0)
                    n2 = seminorm(grid, e, 2.0 * alpha + 2.0)
                    h1_sq_terms.append(n1 * n1)
                    h2_sq_terms.append(n2 * n2)
                    l2_terms.append(grid.l2(e))
                    mass_err = max(mass_err, abs(grid.integral(states[m])
                                                 - grid.integral(states[0])))
                h1_max_sq = max(h1_sq_terms)
                h2_int_sq = EPS ** 2 * tau * sum(h2_sq_terms)
                em = modified_energy(grid, states[1], states[0], EPS, alpha)
                violations = 0
                for m in range(2, nsteps + 1):
                    em_new = modified_energy(grid, states[m], states[m - 1],
                                             EPS, alpha)
                    if em_new > em + 1e-12:
                        violations += 1
                    em = em_new
                h1_sqrt = float(np.sqrt(h1_max_sq))
                h2_sqrt = float(np.sqrt(h2_int_sq))
                row = {
                    "alpha": alpha, "tau": tau, "nsteps": nsteps,
                    "tau_ref": TAU_REF, "N": grid_n, "dim": DIM, "T": T_FINAL,
                    "max_H_alpha_plus_1_sq": h1_max_sq,
                    "rate_H_alpha_plus_1_sq": "",
                    "eps2_time_int_H_2alpha_plus_2_sq": h2_int_sq,
                    "rate_eps2_time_int_H_2alpha_plus_2_sq": "",
                    "max_H_alpha_plus_1": h1_sqrt,
                    "rate_H_alpha_plus_1": "",
                    "sqrt_eps2_time_int_H_2alpha_plus_2": h2_sqrt,
                    "rate_sqrt_eps2_time_int_H_2alpha_plus_2": "",
                    "max_l2": max(l2_terms),
                    "max_picard_iter": max_picard,
                    "mass_error_max": mass_err,
                    "modified_energy_violations": violations,
                    "wall_seconds": elapsed,
                }
                pairs = (
                    ("max_H_alpha_plus_1_sq", "rate_H_alpha_plus_1_sq"),
                    ("eps2_time_int_H_2alpha_plus_2_sq",
                     "rate_eps2_time_int_H_2alpha_plus_2_sq"),
                    ("max_H_alpha_plus_1", "rate_H_alpha_plus_1"),
                    ("sqrt_eps2_time_int_H_2alpha_plus_2",
                     "rate_sqrt_eps2_time_int_H_2alpha_plus_2"),
                )
                for key, rate_key in pairs:
                    if (alpha, key) in prev:
                        row[rate_key] = float(np.log(prev[(alpha, key)]
                                                     / row[key]) / np.log(2.0))
                    prev[(alpha, key)] = row[key]
                rows.append(row)
                r1 = row["rate_H_alpha_plus_1_sq"]
                r2 = row["rate_eps2_time_int_H_2alpha_plus_2_sq"]
                s1 = row["rate_H_alpha_plus_1"]
                s2 = row["rate_sqrt_eps2_time_int_H_2alpha_plus_2"]
                fmt = lambda v: "--" if v == "" else f"{v:.3f}"
                print(f"  tau={tau:.5f}: H1^2={h1_max_sq:.4e} (rate={fmt(r1)}) "
                      f"eps2*int H2^2={h2_int_sq:.4e} (rate={fmt(r2)}) "
                      f"sqrt rates=({fmt(s1)},{fmt(s2)}) "
                      f"max_l2={max(l2_terms):.3e} it={max_picard} "
                      f"({elapsed:.3f}s)")
    path = RESULTS / "three_d_unforced_norm.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
