# Experiment metadata

- Generated: 2026-12-04T18:09:33+08:00
- Python: 3.11.8
- Platform: Windows 10 (numeric results independent of platform)
- NumPy: 1.26.4
- Matplotlib: 3.8.3
- Domain: Omega = (0, 2*pi)^2, periodic
- Interface width eps: 0.1
- Final time T: 0.1
- Temporal-test grid: N = 128, alpha = 1.5
- Spatial-test grids: N = 16, 32, 64, 128; tau = 9.76563e-05
- Energy-test grid: N = 64; taus = 0.05, 0.01, 0.001
- Energy-test random seed: 20261204
- Fixed-point tolerance: 1e-11; maximum iterations: 60
- Startup level phi^1: manufactured_exact(grid, tau) for convergence tests
- Startup level phi^1: first_order_step for the energy test
- Temporal forcing: discrete Fourier symbol lambda_k^alpha
- Spatial forcing: continuous Fourier symbol |2*pi*k/L|^2

## Main convergence and energy experiments (Tests 1--4)

- Script: `run_all.py`; all CSV files in `results/` are produced by actual
  computation with `fractional_ch.py`.
- Temporal convergence: N = 128, alpha = 1.5, T = 0.1, tau = 0.1, 0.05, ...;
  both exact-trace and first-order startup variants are recorded in
  `startup_comparison.csv` (Test 5).

## Supplementary experiments (Tests 5, 7, 8, 11)

- Script: `supplement_experiments.py`
- Startup comparison: N = 128, alpha = 1.5, T = 0.1, tau = 0.1/2^k for k = 1..5;
  both exact-trace and first-order convex-splitting startup.
- Weight comparison: N = 64, alpha = 1.5, T = 1, weights 0.75 and 0.5;
  original discrete energy E_h (not the modified energy) is monitored.
- Dispersion test: N = 64, mode k = 4, amplitude 1e-4, tau = 1e-3, T = 0.2.
- Operator compatibility: N = 16, 32, 64, 128, alpha = 1.5;
  analytic, Gaussian, and single-mode test functions.
- Solver robustness: N = 64, tau = 0.05..0.5, naive startup phi^1 = phi^0;
  undamped Picard and damped fallback with factors 1, 1/2, 1/4.
- Smooth-data energy: N = 64, alpha = 1.5, tau = 0.05, T = 10,
  phi^0 = 0.3 sin(x) cos(y); mass error below 7.3e-15.

## Three-dimensional experiments (Test 12)

- Script: `three_d_experiments.py`; manufactured solution sin(x) cos(y) cos(z) exp(-t).
- Spatial test: alpha = 1.6, N = 8, 16, 32, tau = 0.1/256, continuous Fourier symbol.
- Alpha comparison: N = 16, tau = 0.1/256, alpha = 1.4, 1.5, 1.6, 1.8,
  discrete-symbol forcing; cases alpha <= 1.5 lie outside the range of
  Theorem thm:convergence for d = 3.
- 3D energy test: alpha = 1.6, N = 16, tau = 0.05, T = 2,
  phi0 = 0.3 sin(x) cos(y) cos(z), mass error 2.46e-16.
- FFT helpers use np.fft.fftn/ifftn; the 2D regression at tau = 0.1/32
  reproduces the l2 error 4.276947075852542e-06.

## Robust solver experiments (Test 13)

- Script: `solver_psd_experiments.py`; N = 64, alpha = 1.5, eps = 0.1, T = 1.
- Random zero-mean datum with amplitudes 0.1, 0.6, 1.0; tau = 0.05, 0.1, 0.2, 0.5.
- Naive startup phi^1 = phi^0 deliberately stresses the nonlinear solver.
- Solvers: Picard iteration with damping factors 1, 1/2, 1/4 tried in that
  order (damping only after an undamped failure), preconditioned steepest
  descent (PSD), Newton-CG with Armijo backtracking on J.
- Long run: amplitude 0.6, tau = 0.05, T = 10, Newton-CG;
  modified energy 66.0049 -> 3.9070, 0 violations, mass error 1.67e-15.

## Conditional l2 diagnostic

- Script: `ell2_route_experiments.py`; alpha = 1.5, eps = 0.1, T = 0.1,
  manufactured solution with discrete-symbol forcing, N = 64 and 128.
- l2 rates and max ||A_h^((alpha+1)/2) delta^2 e|| are recorded in ell2_route.csv.
- The strong second-difference quantity decays at least like tau^2 in these runs;
  it is not proved to follow from the scheme.

## Additional experiments (symbol comparison, energy weight, wall clock, morphology)

- Script: `extended_experiments.py`; seed 20261204 for all random data.
- Same-cost symbol comparison (Test 8b): alpha = 1.5, tau = 0.1/256, T = 0.1,
  N = 16, 32, 64, 128; discrete- and exact-symbol forcing; error, full
  Newton solve time, maximum Newton count and step count in
  `symbol_comparison.csv`.
- Modified-energy weight check (Test 6): N = 64, alpha = 1.5, T = 1,
  tau = 0.05, 0.02, 0.01, weights 0.75 and 0.5; original and modified energy
  increase counts in `modified_energy_weight.csv`.
- Wall-clock check (Test 10): one Picard step with adaptive damping fallback
  after warm-up, alpha = 1.5, tau = 0.01, 2D N = 64, 128, 256 and 3D N = 16,
  32, 64; timings and mean inner Picard iterations in `wall_clock.csv`. These
  are indicative, not optimized benchmarks, and measure a different solver
  from the full-run Newton timings above.
- Morphology (Test 16): N = 256, eps = 0.1, tau = 0.05, T = 5, alpha = 1, 1.25,
  1.5, 1.75; zero-mean random initial data of amplitude 0.1 with seed 20261204;
  Picard iteration with damping fallback (factors 1, 1/2, 1/4) and Newton-CG
  if Picard fails. The t=0 state is the true phi0, not the first-order startup.
  Radial structure-factor peaks are interpolated parabolically to give
  `k_cont`; `k_peak` is retained as the integer maximum. The multi-seed CSVs
  omit t=0 because the uncorrelated noise has no well-defined peak; the
  primary-seed table retains its t=0 value as an initial-spectrum check.
  Snapshots are in `figures/morphology_snapshots.png`.
- Morphology robustness: the experiment was rerun for seeds 20261204, 20261205
  and 20261206 with the same N = 256, eps = 0.1, tau = 0.05, T = 5. Per-seed
  values are in `morphology_seed_robustness.csv`; cross-seed mean/min/max
  summaries are in `morphology_seed_summary.csv`. The displayed figure remains
  the primary seed 20261204 snapshot; the LaTeX table `tab:morph_seeds` is
  generated from the summary CSV.

## Figure conventions

- The four line figures use a 3.5 x 2.7 in canvas at 600 dpi (2100 px wide),
  9--10 pt fonts, no in-figure titles, no internal grid, and the temporal legend
  reads `H^alpha_h error`.
- The morphology figure uses a 6 in canvas at 600 dpi (3600 px square) so that,
  when inserted at 0.95\textwidth, its panel labels have the same visual scale
  as the smaller figures inserted at 0.48\textwidth.
- All five figures are exported as PNG and vector PDF with serif/Times fonts,
  a standard (non-tight) bounding box and embedded editable type (pdf.fonttype
  42). The energy figure ordinate is labeled `E^m + |Omega|/4` to match the
  stored-energy convention. The first row of `energy_history.csv` is labelled
  `t = tau` (it is `E^1`, not `E^0`), both in the archived CSV and in
  `fractional_ch.py`.

## Reproducibility

- Reported environment: Python 3.11.8, NumPy 1.26.4, Matplotlib 3.8.3; pinned
  in `requirements.txt`.
- An independent rerun with Python 3.13.2 and NumPy 2.3.5 reproduces the first
  row of `temporal_convergence.csv` to the displayed precision.
- Stochastic scripts use `np.random.default_rng(20261204)`: `run_all.py`,
  `supplement_experiments.py`, `solver_psd_experiments.py`,
  `linf_bootstrap_experiments.py` and `extended_experiments.py`.
- Deterministic scripts: `three_d_experiments.py`,
  `literature_comparison_experiments.py`, `ell2_route_experiments.py`,
  `main_norm_experiments.py`, `spectral_symbol_comparison.py`,
  `three_d_unforced_norm_experiments.py`.

## Main-norm convergence check (Test 1b)

- Script: `main_norm_experiments.py`
- Output: `results/main_norm_convergence.csv`
- Setup: 2D, N = 64, T = 0.1, eps = 0.1, exact-trace startup, discrete-symbol forcing
- Deterministic: no random seed is used
- alpha in {1.25, 1.5, 1.75}; tau in {1/50, 1/100, 1/200, 1/400}
- Norms recorded: l2, H^{alpha+1} and H^{2 alpha+2} seminorms of e^M = phi^M - phi_e(T)

## Unforced 3D main-seminorm self-convergence (Test 12b)

- Script: `three_d_unforced_norm_experiments.py`
- Output: `results/three_d_unforced_norm.csv` (24 rows)
- Setup: 3D, N = 16 and 32, T = 0.1, eps = 0.1, unforced equation, smooth
  zero-mean datum phi^0 = 0.3 sin(x) cos(y) cos(z)
- alpha in {1.6, 1.75, 1.9}; tau in {0.02, 0.01, 0.005, 0.0025}
- Reference trajectory: tau_ref = 0.00015625 = tau_min/16 (640 steps), same
  grid; coarse startup phi^1 taken from the reference at t = tau
- Deterministic: no random seed is used
- Norms recorded: max_m ||A^{(alpha+1)/2} e^m||_{l2}^2 and
  eps^2 tau sum_n ||A^{alpha+1} e^{n+1}||_{l2}^2, plus their rate ratios,
  unsquared norms, max l2 error, max Picard iterations, mass error and
  modified-energy violations
- Wall-clock timing uses `time.perf_counter()`
