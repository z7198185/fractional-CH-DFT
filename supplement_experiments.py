"""Supplementary numerical experiments: startup comparison, weight comparison,
dispersion relation, operator compatibility, solver convergence and smooth-data
energy history."""

from __future__ import annotations

import csv
import os

import numpy as np

from fractional_ch import (Grid, FFT, IFFT, chi, energy, modified_energy,
                           evolve, first_order_step, manufactured_exact,
                           make_forcing, _picard, _solve_step)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

EPS = 0.1
ALPHA = 1.5
T_FINAL = 0.1


def write_csv(name, header, rows):
    path = os.path.join(RESULTS, name)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"  wrote {path}")


def rates(errors):
    return ["" if i == 0 else f"{np.log(errors[i-1]/errors[i])/np.log(2):.3f}"
            for i in range(len(errors))]


def startup_comparison():
    print("Audit X7: startup comparison")
    N, T = 128, 0.1
    grid = Grid(N, dim=2)
    forcing = make_forcing(grid, EPS, ALPHA)
    taus = [0.1 / 2**k for k in range(1, 6)]
    exact = manufactured_exact(grid, T)
    out = []
    for tau in taus:
        phi0 = manufactured_exact(grid, 0.0)
        row = [tau]
        for mode in ("exact", "first_order"):
            if mode == "exact":
                phi1 = manufactured_exact(grid, tau)
            else:
                phi1 = first_order_step(grid, phi0, tau, EPS, ALPHA, forcing)
            phi, _ = evolve(grid, phi0, phi1, T, tau, EPS, ALPHA, forcing)
            row.append(grid.l2(phi - exact))
        out.append(row)
    rs_exact = rates([r[1] for r in out])
    rs_first = rates([r[2] for r in out])
    for r, a, b in zip(out, rs_exact, rs_first):
        r.extend([a, b])
    write_csv("startup_comparison.csv",
              ["tau", "err_exact_start", "err_first_order_start",
               "rate_exact", "rate_first_order"], out)


def weight_comparison():
    print("Audit X4: weight comparison")
    rng = np.random.default_rng(20261204)
    grid = Grid(64, dim=2)
    phi0 = rng.uniform(-0.1, 0.1, grid.shape)
    phi0 -= np.mean(phi0)
    rows = []
    for tau in [0.05, 0.02, 0.01]:
        for w in [0.75, 0.5]:
            phi1 = first_order_step(grid, phi0, tau, EPS, ALPHA)
            nsteps = int(round(1.0 / tau))
            hist = [energy(grid, phi1, EPS, ALPHA)]
            phi_m1, phi_m = phi0.copy(), phi1.copy()
            maxit = 0
            for m in range(1, nsteps):
                zero = np.zeros(grid.shape, dtype=complex)
                phi_new, its = _solve_step(grid, phi_m, phi_m1, tau, EPS,
                                           ALPHA, zero, weight=w)
                maxit = max(maxit, its)
                phi_m1, phi_m = phi_m, phi_new
                hist.append(energy(grid, phi_m, EPS, ALPHA))
            violations = sum(hist[i+1] > hist[i] + 1e-12
                             for i in range(len(hist)-1))
            rows.append([tau, w, hist[0], hist[-1], violations, maxit,
                         float(np.max(hist) - np.min(hist))])
    write_csv("weight_comparison.csv",
              ["tau", "weight", "Eh_start", "Eh_final", "Eh_increases",
               "max_picard_iter", "Eh_range"], rows)


def dispersion_alpha():
    print("Audit X3: alpha effect via dispersion")
    grid = Grid(64, dim=2)
    x = grid.h * np.arange(grid.N)
    X, _ = np.meshgrid(x, x, indexing="ij")
    k = 4
    A = 1e-4
    tau, T = 1e-3, 0.2
    rows = []
    for alpha in [1.0, 1.25, 1.5, 1.75]:
        phi0 = A * np.sin(k * X)
        phi1 = phi0 * (1.0 + (k*k - EPS**2 * k**(2+2*alpha)) * tau)
        phi, _ = evolve(grid, phi0, phi1, T, tau, EPS, alpha)
        amp = 2.0 * np.mean(phi * np.sin(k * X))
        sigma_num = np.log(amp / A) / T
        sigma_theory = k*k - EPS**2 * k**(2+2*alpha)
        rows.append([alpha, sigma_theory, sigma_num, amp])
    write_csv("dispersion_alpha.csv",
              ["alpha", "sigma_theory", "sigma_numeric", "final_amplitude"], rows)


def operator_compatibility():
    print("Audit X5: operator compatibility")
    rows = []
    for N in [16, 32, 64, 128]:
        grid = Grid(N, dim=2)
        x = grid.h * np.arange(grid.N)
        X, Y = np.meshgrid(x, x, indexing="ij")
        tests = {
            "analytic": np.exp(np.sin(X) + np.cos(Y)),
            "gaussian": np.exp(-8.0*((X-np.pi)**2 + (Y-np.pi)**2)),
            "low_mode": np.sin(X) * np.cos(Y),
        }
        for name, v in tests.items():
            err = grid.l2(grid.discrete_frac(v, ALPHA/2.0)
                          - grid.exact_frac(v, ALPHA/2.0))
            rows.append([N, name, err])
    by_test = {}
    for row in rows:
        by_test.setdefault(row[1], []).append(row)
    for name, sub in by_test.items():
        rs = rates([r[2] for r in sub])
        for r, rate in zip(sub, rs):
            r.append(rate)
    write_csv("operator_compatibility.csv",
              ["N", "test_function", "operator_error", "rate"], rows)


def solver_convergence():
    print("Audit X1: solver convergence map")
    rng = np.random.default_rng(20261204)
    grid = Grid(64, dim=2)
    phi_base = rng.uniform(-0.1, 0.1, grid.shape)
    phi_base -= np.mean(phi_base)
    zero = np.zeros(grid.shape, dtype=complex)
    rows = []
    for tau in [0.05, 0.06, 0.08, 0.1, 0.15, 0.2, 0.25, 0.5]:
        # Use the naive startup phi^1 = phi^0 to expose Picard sensitivity.
        phi1 = phi_base.copy()
        _, its_undamped, ok_undamped = _picard(
            grid, phi1, phi_base, tau, EPS, ALPHA, zero, 0.75, 1.0, 1e-11, 60)
        try:
            _, its_damped = _solve_step(
                grid, phi1, phi_base, tau, EPS, ALPHA, zero, weight=0.75)
            ok_damped = True
        except RuntimeError:
            its_damped, ok_damped = 60, False
        rows.append([tau, ok_undamped, its_undamped, ok_damped, its_damped])
    write_csv("solver_convergence.csv",
              ["tau", "undamped_ok", "undamped_iter", "damped_ok", "damped_iter"], rows)


def smooth_energy():
    print("Audit X2: smooth-initial energy")
    grid = Grid(64, dim=2)
    x = grid.h * np.arange(grid.N)
    X, Y = np.meshgrid(x, x, indexing="ij")
    phi0 = 0.3 * np.sin(X) * np.cos(Y)
    tau, T = 0.05, 10.0
    phi1 = first_order_step(grid, phi0, tau, EPS, ALPHA)
    nsteps = int(round(T / tau))
    phi_m1, phi_m = phi0.copy(), phi1.copy()
    mass0 = grid.integral(phi_m)
    zero = np.zeros(grid.shape, dtype=complex)
    rows = []
    for m in range(nsteps):
        Eh = energy(grid, phi_m, EPS, ALPHA)
        Ec = modified_energy(grid, phi_m, phi_m1, EPS, ALPHA)
        rows.append([m*tau, Eh, Eh - grid.volume/4.0, Ec,
                     abs(grid.integral(phi_m) - mass0)])
        if m == nsteps - 1:
            break
        phi_new, _ = _solve_step(grid, phi_m, phi_m1, tau, EPS, ALPHA, zero)
        phi_m1, phi_m = phi_m, phi_new
    write_csv("energy_smooth.csv",
              ["time", "Eh_full", "Eh_shifted", "modified_energy", "mass_error"], rows)


def main():
    startup_comparison()
    weight_comparison()
    dispersion_alpha()
    operator_compatibility()
    solver_convergence()
    smooth_energy()
    print("Audit experiments done.")


if __name__ == "__main__":
    main()
