"""Deterministic discrete-symbol vs exact-symbol (spectral) accuracy comparison.

Both schemes advance the same second-order convex-splitting time discretization
on the same manufactured solution phi_e = sin(x) cos(y) exp(-t) with the same
continuous-symbol forcing (fractional_ch.make_forcing_exact).  The only
difference is the fractional Laplacian symbol used inside the nonlinear solve:

  * "discrete": lambda_k = (4/h^2) sum_i sin^2(k_i h / 2)   (paper's scheme)
  * "exact":    |K_k|^2, applied via fractional_ch.Grid.exact_frac

Errors are measured in a common l2 and continuous H^alpha seminorm (using
Grid.exact_frac) so that the two spatial discretizations are compared on equal
terms.  Expected behaviour: the discrete symbol is limited to O(h^p), p=2,
while the exact symbol converges spectrally until the O(tau^2) temporal floor.

No random numbers are used; no existing script, CSV or figure is modified.

Usage: python3 spectral_symbol_comparison.py
Output: results/spectral_symbol_comparison.csv
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from fractional_ch import (FFT, IFFT, Grid, chi, evolve, make_forcing_exact,
                           manufactured_exact)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

EPS = 0.1
ALPHA = 1.5
T_FINAL = 0.1
NS = (16, 32, 64, 128)
TAUS = (0.1 / 64, 0.1 / 256)
TOL = 1e-11
MAXIT = 60
WEIGHT = 0.75


def _exact_picard(grid: Grid, phi_m: np.ndarray, phi_m1: np.ndarray,
                  tau: float, f_mid_hat: np.ndarray,
                  damping: float) -> tuple[np.ndarray, int, bool]:
    lam = grid.K2              # exact continuous symbol |K_k|^2
    lam_alpha = lam ** ALPHA
    denom = 1.0 + WEIGHT * EPS ** 2 * tau * lam * lam_alpha
    phat_m = FFT(phi_m)
    phat_m1 = FFT(phi_m1)
    tilde_hat = 1.5 * phat_m - 0.5 * phat_m1
    rhs0 = (phat_m + tau * lam * tilde_hat
            - (1.0 - WEIGHT) * EPS ** 2 * tau * lam * lam_alpha * phat_m1
            + tau * f_mid_hat)
    phi_iter = 2.0 * phi_m - phi_m1
    for it in range(1, MAXIT + 1):
        chi_hat = FFT(chi(phi_iter, phi_m))
        phat_new = (rhs0 - tau * lam * chi_hat) / denom
        phi_new = np.real(IFFT(phat_new))
        if np.max(np.abs(phi_new - phi_iter)) < TOL:
            return phi_new, it, True
        phi_iter = (1.0 - damping) * phi_iter + damping * phi_new
    return phi_iter, MAXIT, False


def evolve_exact_symbol(grid: Grid, phi0: np.ndarray, phi1: np.ndarray,
                        tau: float, forcing) -> tuple[np.ndarray, int]:
    nsteps = int(round(T_FINAL / tau))
    phi_m1, phi_m = phi0.copy(), phi1.copy()
    max_iter = 0
    for m in range(1, nsteps):
        f = forcing((m + 0.5) * tau, None)
        f = f - np.mean(f)
        fhat = FFT(f)
        ok = False
        for damping in (1.0, 0.5, 0.25):
            phi_new, its, ok = _exact_picard(grid, phi_m, phi_m1, tau,
                                             fhat, damping)
            max_iter = max(max_iter, its)
            if ok:
                break
        if not ok:
            raise RuntimeError(f"exact-symbol Picard failed at N={grid.N}, "
                               f"tau={tau}, step={m}")
        phi_m1, phi_m = phi_m, phi_new
    return phi_m, max_iter


def main() -> None:
    rows = []
    for tau in TAUS:
        prev = {}
        for N in NS:
            grid = Grid(N=N, dim=2)
            forcing = make_forcing_exact(grid, EPS, ALPHA)
            phi0 = manufactured_exact(grid, 0.0)
            phi1 = manufactured_exact(grid, tau)
            exact_end = manufactured_exact(grid, T_FINAL)
            for symbol in ("discrete", "exact"):
                t0 = time.perf_counter()
                if symbol == "discrete":
                    phi, info = evolve(grid, phi0, phi1, T_FINAL, tau, EPS,
                                       ALPHA, forcing=forcing)
                    max_iter = info["max_iter"]
                else:
                    phi, max_iter = evolve_exact_symbol(grid, phi0, phi1,
                                                        tau, forcing)
                elapsed = time.perf_counter() - t0
                diff = phi - exact_end
                l2 = grid.l2(diff)
                h_alpha = grid.l2(grid.exact_frac(diff, ALPHA / 2.0))
                row = {
                    "alpha": ALPHA, "N": N, "tau": tau, "symbol": symbol,
                    "eps": EPS, "T": T_FINAL,
                    "l2_error": l2, "rate_l2": "",
                    "H_alpha_error": h_alpha, "rate_H_alpha": "",
                    "max_picard_iter": max_iter, "wall_seconds": elapsed,
                }
                key = (tau, symbol)
                if key in prev:
                    row["rate_l2"] = float(np.log(prev[key][0] / l2)
                                           / np.log(2.0))
                    row["rate_H_alpha"] = float(np.log(prev[key][1] / h_alpha)
                                                / np.log(2.0))
                prev[key] = (l2, h_alpha)
                rows.append(row)
                print(f"tau={tau:.7f} N={N:3d} {symbol:8s}: "
                      f"l2={l2:.4e} (rate={row['rate_l2']}) "
                      f"H^alpha={h_alpha:.4e} (rate={row['rate_H_alpha']}) "
                      f"it={max_iter} ({elapsed:.3f}s)")
    path = RESULTS / "spectral_symbol_comparison.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
