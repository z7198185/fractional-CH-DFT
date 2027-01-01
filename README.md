# Fractional Cahn--Hilliard: DFT-symbol convex-splitting scheme

Code and data for the paper *A Second-Order Energy-Stable DFT-Symbol Scheme for
the Strongly Fractional Cahn--Hilliard Equation with Convergence Analysis*
(Jing Guo, School of Computer Engineering, Suzhou Polytechnic University).

The solver implements the second-order convex-splitting scheme on the periodic
box $\Omega=(0,2\pi)^d$ ($d=2,3$). The discrete fractional Laplacian is defined
by the eigenvalues $\lambda_k$ of the centred-difference Laplacian and applied
through the FFT. All reported tables and figures are produced by the scripts in
this directory.

## Contents

| File | Purpose |
|------|---------|
| `fractional_ch.py` | Solver: grid, operators, secant nonlinearity, Picard iteration with adaptive damping fallback, Newton--CG and preconditioned steepest-descent variants, energy functionals, manufactured solutions |
| `run_all.py` | Convergence, energy-stability and $\alpha$-effect experiments; writes `results/` CSVs and calls `plot_results.py` |
| `supplement_experiments.py` | Startup comparison, modified-energy weight comparison, dispersion relation, operator compatibility, solver convergence, smooth-data energy history |
| `extended_experiments.py` | Symbol-cost comparison, modified-energy weight, wall clock, morphology snapshots and structure-factor diagnostics |
| `three_d_experiments.py` | Three-dimensional convergence and energy tests |
| `solver_psd_experiments.py` | Picard vs preconditioned steepest descent vs Newton--CG |
| `linf_bootstrap_experiments.py` | Maximum discrete $L^\infty$ norm over time (Test 14) |
| `literature_comparison_experiments.py` | Dispersion comparison with the weaker fractional family and the classical endpoint |
| `ell2_route_experiments.py` | Diagnostic for the non-telescoping cross term in the attempted $\ell^2$ estimate |
| `main_norm_experiments.py` | Main-seminorm convergence check of Test 1b; writes `results/main_norm_convergence.csv` (deterministic) |
| `spectral_symbol_comparison.py` | Exact-symbol realization of Test 9b; writes `results/spectral_symbol_comparison.csv` (deterministic) |
| `three_d_unforced_norm_experiments.py` | Unforced 3D main-seminorm self-convergence of Test 12b (N = 16, 32; tau_ref = tau_min/16); writes `results/three_d_unforced_norm.csv` (deterministic) |
| `instability_band_experiments.py` | Deterministic instability-band probe of Test 16b; writes `results/instability_band.csv` |
| `plot_results.py` | Publication figures from the CSV files |
| `results/` | CSV data and `EXPERIMENT_METADATA.md` |
| `figures/` | PNG and PDF figures (600 dpi) |
| `requirements.txt` | Python package versions used for the reported runs |

## Requirements

Python 3.11 with NumPy 1.26.4 and Matplotlib 3.8.3 are the versions that
produced the reported results (`requirements.txt`). The solver itself needs
only NumPy; Matplotlib is used for the figures. No compiled extensions are
required and the code runs on Linux, macOS and Windows.

## Usage

```bash
python3 -m pip install -r requirements.txt
python3 run_all.py
python3 supplement_experiments.py
python3 extended_experiments.py
python3 three_d_experiments.py
python3 solver_psd_experiments.py
python3 linf_bootstrap_experiments.py
python3 literature_comparison_experiments.py
python3 ell2_route_experiments.py
python3 main_norm_experiments.py
python3 spectral_symbol_comparison.py
python3 three_d_unforced_norm_experiments.py
python3 instability_band_experiments.py
```

Random initial data use `numpy.random.default_rng(20261204)` (additional
morphology seeds 20261205 and 20261206). Deterministic scripts —
`three_d_experiments.py`, `literature_comparison_experiments.py`,
`ell2_route_experiments.py`, `main_norm_experiments.py`,
`spectral_symbol_comparison.py` and `three_d_unforced_norm_experiments.py` —
need no seed.
The nonlinear tolerance is `1e-11` with at most 60 iterations; the production
runs use Picard iteration with damping factors `1, 1/2, 1/4` tried after an
undamped failure. `results/EXPERIMENT_METADATA.md` records the settings for each
experiment.

## Notes

- The discrete operator is $(-\Delta_h)^{\alpha/2}$ with DFT symbol
  $\lambda_k^{\alpha/2}$, where $\lambda_k=(4/h^2)\sum_i\sin^2(\pi k_i/N)$.
  For $0<p\le2$ its symbol differs from $|K_k|^\alpha$ by $O(h^p|K_k|^{\alpha+p})$,
  so the spatial consistency is of order $p$ (second order for $p=2$).
- The convergence tests use manufactured solutions. Forcing evaluated with the
  discrete symbol measures temporal consistency; forcing evaluated with
  $|2\pi k/L|^{2\alpha}$ also exposes the spatial symbol error.
- `results/EXPERIMENT_METADATA.md` lists, for every CSV file, the script, grid,
  time step, seed and solver that generated it.
