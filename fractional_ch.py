"""
Fractional Cahn-Hilliard solver for the second-order convex-splitting scheme
with the DFT-symbol fractional Laplacian used in the manuscript.

PDE:      phi_t = Delta mu,   mu = phi^3 - phi + eps^2 (-Delta)^alpha phi
Domain:   Omega = (0, 2*pi)^d, periodic, d = 2 (d=3 supported via nd arrays)
Operator: (-Delta)^alpha has Fourier symbol |k|^(2*alpha),  alpha in (1,2).
          Discrete: lambda_k = (4/h^2) sum_i sin^2(pi k_i / N), symbol lambda_k^alpha.

Scheme (second-order convex splitting):
    (phi^{m+1}-phi^m)/tau = Delta_h mu^{m+1/2}
    mu^{m+1/2} = chi(phi^{m+1},phi^m) - tilde_phi^{m+1/2}
                 + eps^2 (-Delta_h)^alpha hat_phi^{m+1/2}
    chi(a,b)   = (a+b)(a^2+b^2)/4                     [secant of phi^4/4]
    tilde_phi  = 3/2 phi^m - 1/2 phi^{m-1}
    hat_phi    = 3/4 phi^{m+1} + 1/4 phi^{m-1}

Fourier solve for phi^{m+1} (derived by moving implicit terms to the left):
    phi_hat^{m+1} = [ phi_hat^m + tau*lam*tilde_hat - tau*lam*chi_hat
                      - (eps^2/4)*tau*lam^(1+alpha)*phi_hat^{m-1} + tau*f_hat ]
                    / [ 1 + (3*eps^2/4)*tau*lam^(1+alpha) ]
with a fixed-point iteration on chi_hat.  The k=0 mode has lam=0, so mass is
conserved exactly (provided the forcing has zero mean).

Only numpy is required.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass

# Dimension-agnostic FFT: works for both the 2D production tests and the
# 3D validation experiments.  np.fft.fftn/ifftn reduce to fft2/ifft2 in 2D.
FFT = np.fft.fftn
IFFT = np.fft.ifftn


# ---------------------------------------------------------------------------
# Grid and spectral operators
# ---------------------------------------------------------------------------

@dataclass
class Grid:
    """Periodic grid on (0, 2*pi)^d."""
    N: int
    dim: int = 2
    L: float = 2.0 * np.pi

    def __post_init__(self) -> None:
        self.h = self.L / self.N
        # Angular wavenumbers consistent with numpy's FFT ordering.
        kval = 2.0 * np.pi * np.fft.fftfreq(self.N, d=self.h)
        axes = np.meshgrid(*[kval] * self.dim, indexing="ij")
        self.K2 = sum(k * k for k in axes)                    # exact |k|^2
        self.lam = (4.0 / self.h**2) * sum(
            np.sin(k * self.h / 2.0) ** 2 for k in axes       # discrete lambda_k
        )
        self.shape = (self.N,) * self.dim
        self.volume = self.L ** self.dim

    def discrete_frac(self, u: np.ndarray, power: float) -> np.ndarray:
        """Apply (-Delta_h)^power to u (power = alpha or alpha/2)."""
        return np.real(IFFT(self.lam ** power * FFT(u)))

    def exact_frac(self, u: np.ndarray, power: float) -> np.ndarray:
        """Apply continuous (-Delta)^power using exact |k|^2 symbol."""
        return np.real(IFFT(self.K2 ** power * FFT(u)))

    def l2(self, u: np.ndarray) -> float:
        """Discrete l2 norm: sqrt(h^d sum u^2)."""
        return float(np.sqrt(self.h**self.dim * np.sum(u * u)))

    def integral(self, u: np.ndarray) -> float:
        return float(self.h**self.dim * np.sum(u))


# ---------------------------------------------------------------------------
# Nonlinearity and energy
# ---------------------------------------------------------------------------

def chi(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Secant of F_c(phi) = phi^4/4: (a+b)(a^2+b^2)/4."""
    return 0.25 * (a + b) * (a * a + b * b)


def energy(grid: Grid, phi: np.ndarray, eps: float, alpha: float) -> float:
    """E_h(phi) = int [1/4 (phi^2-1)^2 + eps^2/2 |(-Delta)^{alpha/2} phi|^2]."""
    bulk = 0.25 * (phi**2 - 1.0) ** 2
    w = grid.discrete_frac(phi, alpha / 2.0)
    return float(grid.h**grid.dim * np.sum(bulk) + 0.5 * eps**2 * grid.l2(w) ** 2)


def modified_energy(grid: Grid, phi: np.ndarray, phi_old: np.ndarray,
                    eps: float, alpha: float) -> float:
    """Modified energy E^m of text eq. (30)."""
    d = phi - phi_old
    wd = grid.discrete_frac(d, alpha / 2.0)
    return (energy(grid, phi, eps, alpha)
            + 0.25 * grid.l2(d) ** 2
            + (eps**2 / 8.0) * grid.l2(wd) ** 2)


# ---------------------------------------------------------------------------
# Time stepping
# ---------------------------------------------------------------------------

def _picard(grid: Grid, phi_m: np.ndarray, phi_m1: np.ndarray,
            tau: float, eps: float, alpha: float, f_mid_hat: np.ndarray,
            weight: float, damping: float, tol: float, maxit: int):
    """Inner Picard iteration with optional damping; returns (phi, its, ok)."""
    lam = grid.lam
    lam_alpha = lam ** alpha
    denom = 1.0 + weight * eps**2 * tau * lam * lam_alpha

    phat_m = FFT(phi_m)
    phat_m1 = FFT(phi_m1)
    tilde_hat = 1.5 * phat_m - 0.5 * phat_m1

    rhs0 = (phat_m + tau * lam * tilde_hat
            - (1.0 - weight) * eps**2 * tau * lam * lam_alpha * phat_m1
            + tau * f_mid_hat)

    phi_iter = 2.0 * phi_m - phi_m1
    for it in range(1, maxit + 1):
        chi_hat = FFT(chi(phi_iter, phi_m))
        phat_new = (rhs0 - tau * lam * chi_hat) / denom
        phi_new = np.real(IFFT(phat_new))
        if np.max(np.abs(phi_new - phi_iter)) < tol:
            return phi_new, it, True
        phi_iter = (1.0 - damping) * phi_iter + damping * phi_new
    return phi_iter, maxit, False


def _solve_step(grid: Grid, phi_m: np.ndarray, phi_m1: np.ndarray,
                tau: float, eps: float, alpha: float, f_mid_hat: np.ndarray,
                tol: float = 1e-11, maxit: int = 60, weight: float = 0.75):
    """One weighted convex-splitting step.

    A damped Picard fallback is used when the undamped iteration fails; this
    addresses solver robustness, not the unconditional energy law of the
    time-discrete scheme.
    """
    for damping in (1.0, 0.5, 0.25):
        phi_new, its, ok = _picard(grid, phi_m, phi_m1, tau, eps, alpha,
                                   f_mid_hat, weight, damping, tol, maxit)
        if ok:
            return phi_new, its
    raise RuntimeError(f"Picard iteration failed for weight={weight:g}")


def _a_inv_norm(hat_r: np.ndarray, grid: Grid) -> float:
    """sqrt(<r, (-Delta_h)^{-1} r>_h) from Fourier coefficients."""
    lam_safe = np.where(grid.lam > 0.0, grid.lam, 1.0)
    val = np.sum(np.abs(hat_r[..., :]) ** 2 / lam_safe)
    return float(np.sqrt(grid.h ** grid.dim * val))


def _psd_solve_step(grid: Grid, phi_m: np.ndarray, phi_m1: np.ndarray,
                    tau: float, eps: float, alpha: float,
                    f_mid_hat: np.ndarray, weight: float = 0.75,
                    tol: float = 1e-11, maxit: int = 60):
    """Preconditioned steepest descent with Armijo backtracking.

    The nonlinear scheme is the gradient of a strictly convex functional on
    the zero-mean grid functions.  Here the residual is the Fourier
    representation of tau*A*grad J, preconditioned by the positive diagonal
    operator I + weight*eps^2*tau*A^(1+alpha).  Armijo backtracking on the
    A^{-1}-weighted residual norm gives a globally decreasing merit and a
    robust alternative to the Picard contraction.
    """
    lam = grid.lam
    lam_alpha = lam ** alpha
    precond = 1.0 + weight * eps**2 * tau * lam * lam_alpha
    phat_m = FFT(phi_m)
    phat_m1 = FFT(phi_m1)
    tilde_hat = 1.5 * phat_m - 0.5 * phat_m1

    def residual(phi):
        phi_hat = FFT(phi)
        chi_hat = FFT(chi(phi, phi_m))
        return ((1.0 + weight * eps**2 * tau * lam * lam_alpha) * phi_hat
                - phat_m - tau * lam * tilde_hat
                + (1.0 - weight) * eps**2 * tau * lam * lam_alpha * phat_m1
                - tau * f_mid_hat + tau * lam * chi_hat)

    phi = 2.0 * phi_m - phi_m1
    phi -= np.mean(phi)
    r_hat = residual(phi)
    merit = _a_inv_norm(r_hat, grid) ** 2

    for it in range(1, maxit + 1):
        if np.sqrt(merit) < tol:
            return phi, it
        d_hat = -r_hat / precond
        d = np.real(IFFT(d_hat))
        d -= np.mean(d)
        d_norm = grid.l2(d)
        if d_norm == 0.0:
            return phi, it

        step = 1.0
        accepted = False
        for _ in range(30):
            trial = phi + step * d
            trial -= np.mean(trial)
            r_trial = residual(trial)
            m_trial = _a_inv_norm(r_trial, grid) ** 2
            if m_trial <= (1.0 - 1e-4 * step) * merit:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            return phi, it

        if np.max(np.abs(step * d)) < tol:
            phi = trial
            return phi, it
        phi, r_hat, merit = trial, r_trial, m_trial
    return phi, maxit


def _apply_Ainv(grid: Grid, u: np.ndarray) -> np.ndarray:
    """Apply (-Delta_h)^{-1} on the zero-mean subspace."""
    lam_safe = np.where(grid.lam > 0.0, grid.lam, 1.0)
    return np.real(IFFT(FFT(u) / lam_safe))


def _apply_Aalpha(grid: Grid, u: np.ndarray, alpha: float) -> np.ndarray:
    return np.real(IFFT((grid.lam ** alpha) * FFT(u)))


def _newton_cg_solve_step(grid: Grid, phi_m: np.ndarray, phi_m1: np.ndarray,
                          tau: float, eps: float, alpha: float,
                          f_mid_hat: np.ndarray, weight: float = 0.75,
                          tol: float = 1e-11, maxit: int = 60,
                          cg_maxit: int = 80):
    """Globally damped Newton--CG solver for one convex-splitting step.

    The step is the unique minimiser of the strictly convex functional J over
    zero-mean grid functions.  The Newton direction is computed by CG for the
    Hessian H = tau^{-1}A^{-1} + q(phi) + (3 eps^2/4) A^alpha, where
    q = d/dphi chi(phi,phi_m) >= 0, and an Armijo line search on J gives
    global descent.
    """
    lam = grid.lam
    phat_m = FFT(phi_m)
    phat_m1 = FFT(phi_m1)
    tilde = 1.5 * phi_m - 0.5 * phi_m1
    f_mid = np.real(IFFT(f_mid_hat))
    g = (-tilde + 0.25 * eps**2 * _apply_Aalpha(grid, phi_m1, alpha)
         - _apply_Ainv(grid, f_mid))

    def functional(phi):
        diff = phi - phi_m
        kin = (0.5 / tau) * grid.integral(diff * _apply_Ainv(grid, diff))
        sec_and_bulk = grid.h ** grid.dim * np.sum(
            phi**4 / 16.0 + phi**3 * phi_m / 12.0
            + phi**2 * phi_m**2 / 8.0 + phi_m**3 * phi / 4.0)
        frac = (3.0 * eps**2 / 8.0) * grid.l2(
            np.real(IFFT((lam ** (alpha / 2.0)) * FFT(phi)))) ** 2
        source = grid.integral(g * phi)
        return kin + sec_and_bulk + frac + source

    def hessian_apply(phi, u):
        q = (3.0 * phi**2 + 2.0 * phi * phi_m + phi_m**2) / 4.0
        frac = (3.0 * eps**2 / 4.0) * _apply_Aalpha(grid, u, alpha)
        return _apply_Ainv(grid, u) / tau + q * u + frac

    phi = 2.0 * phi_m - phi_m1
    phi -= np.mean(phi)
    j_val = functional(phi)

    for it in range(1, maxit + 1):
        grad = (_apply_Ainv(grid, phi - phi_m) / tau
                + chi(phi, phi_m)
                + (3.0 * eps**2 / 4.0) * _apply_Aalpha(grid, phi, alpha)
                + g)
        rhs = -grad
        rhs -= np.mean(rhs)

        # CG for H d = rhs in the standard l2 inner product.
        d = np.zeros_like(phi)
        r = rhs.copy()
        p = r.copy()
        rsold = grid.integral(r * r)
        for _ in range(cg_maxit):
            if np.sqrt(max(rsold, 0.0)) < 1e-13:
                break
            Ap = hessian_apply(phi, p)
            denom = grid.integral(p * Ap)
            if denom <= 0.0:
                break
            step_cg = rsold / denom
            d += step_cg * p
            r -= step_cg * Ap
            rsnew = grid.integral(r * r)
            if np.sqrt(max(rsnew, 0.0)) < 1e-13:
                break
            p = r + (rsnew / rsold) * p
            rsold = rsnew
        d -= np.mean(d)

        if grid.l2(d) < tol:
            return phi, it

        step = 1.0
        accepted = False
        for _ in range(40):
            trial = phi + step * d
            trial -= np.mean(trial)
            j_trial = functional(trial)
            if j_trial <= j_val + 1e-4 * step * grid.integral(grad * d):
                accepted = True
                break
            step *= 0.5
        if not accepted:
            return phi, it
        if np.max(np.abs(step * d)) < tol:
            return trial, it
        phi, j_val = trial, j_trial
    return phi, maxit


def first_order_step(grid: Grid, phi0: np.ndarray, tau: float,
                     eps: float, alpha: float, forcing=None,
                     tol: float = 1e-11, maxit: int = 60) -> np.ndarray:
    """First-order convex splitting, used only to initialize phi^1."""
    lam = grid.lam
    lam_alpha = lam ** alpha
    denom = 1.0 + eps**2 * tau * lam * lam_alpha
    phat0 = FFT(phi0)
    rhs0 = phat0 + tau * lam * phat0
    if forcing is not None:
        f = forcing(0.5 * tau, None)
        f = f - np.mean(f)
        rhs0 = rhs0 + tau * FFT(f)
    phi_iter = phi0.copy()
    for _ in range(maxit):
        chi_hat = FFT(chi(phi_iter, phi0))
        phi_new = np.real(IFFT((rhs0 - tau * lam * chi_hat) / denom))
        if np.max(np.abs(phi_new - phi_iter)) < tol:
            return phi_new
        phi_iter = phi_new
    raise RuntimeError("initialization iteration did not converge")


def evolve(grid: Grid, phi0: np.ndarray, phi1: np.ndarray, T: float, tau: float,
           eps: float, alpha: float, forcing=None, record_energy: bool = False,
           weight: float = 0.75, solver: str = "picard"):
    """
    Evolve from phi^0, phi^1 to time T.

    forcing(t, phi_exact) -> array or None; returns f(x,t) for manufactured tests.
    Returns (phi_final, info) where info holds max iterations, energy history, etc.
    """
    nsteps = int(round(T / tau))
    if nsteps < 2:
        raise ValueError("T/tau must be at least 2; use a smaller time step")
    phi_m1, phi_m = phi0.copy(), phi1.copy()
    max_iter = 0
    history = []
    if record_energy:
        history.append((tau, modified_energy(grid, phi_m, phi_m1, eps, alpha)))

    for m in range(1, nsteps):
        if forcing is None:
            fhat = np.zeros_like(FFT(phi_m))
        else:
            f = forcing((m + 0.5) * tau, None)
            f = f - np.mean(f)                      # enforce zero mean
            fhat = FFT(f)
        if solver == "picard":
            phi_new, its = _solve_step(grid, phi_m, phi_m1, tau, eps, alpha,
                                       fhat, weight=weight)
        elif solver == "psd":
            phi_new, its = _psd_solve_step(grid, phi_m, phi_m1, tau, eps,
                                           alpha, fhat, weight=weight)
        elif solver == "newton":
            phi_new, its = _newton_cg_solve_step(grid, phi_m, phi_m1, tau,
                                                 eps, alpha, fhat,
                                                 weight=weight)
        else:
            raise ValueError(f"unknown solver: {solver}")
        max_iter = max(max_iter, its)
        phi_m1, phi_m = phi_m, phi_new
        if record_energy:
            history.append(((m + 1) * tau,
                            modified_energy(grid, phi_m, phi_m1, eps, alpha)))

    return phi_m, {"max_iter": max_iter, "energy": history,
                   "nsteps": nsteps, "tau": tau}


# ---------------------------------------------------------------------------
# Manufactured solution
# ---------------------------------------------------------------------------

def manufactured_exact(grid: Grid, t: float) -> np.ndarray:
    """Manufactured solution on (0,2pi)^d.

    d=2: sin(x) cos(y) exp(-t); d=3: sin(x) cos(y) cos(z) exp(-t).
    """
    x = grid.h * np.arange(grid.N)
    axes = np.meshgrid(*[x] * grid.dim, indexing="ij")
    value = np.ones(grid.shape)
    for i, X in enumerate(axes):
        value = value * (np.sin(X) if i == 0 else np.cos(X))
    return value * np.exp(-t)


def make_forcing(grid: Grid, eps: float, alpha: float):
    """
    Build f(x,t) = phi_t - Delta_h (phi^3 - phi + eps^2 (-Delta_h)^alpha phi)
    for the manufactured solution, evaluated with the SAME discrete operators
    as the scheme.  The pointwise manufactured solution then satisfies the
    semi-discrete equations exactly, so temporal refinement shows pure
    temporal order (no spatial-error floor).
    """
    def forcing(t: float, _unused=None) -> np.ndarray:
        phi = manufactured_exact(grid, t)
        phihat = FFT(phi)
        muhat = FFT(phi**3 - phi) + eps**2 * (grid.lam ** alpha) * phihat
        # Delta_h has Fourier symbol -lambda_k.
        fhat = -phihat + grid.lam * muhat
        return np.real(IFFT(fhat))
    return forcing


def make_forcing_exact(grid: Grid, eps: float, alpha: float):
    """
    Manufactured forcing built from the CONTINUOUS Fourier symbol |k|^2.
    Used only for spatial-convergence tests: the discrete scheme then sees a
    residual from the operator mismatch, which is the quantity we measure.
    """
    def forcing(t: float, _unused=None) -> np.ndarray:
        phi = manufactured_exact(grid, t)
        phihat = FFT(phi)
        muhat = FFT(phi**3 - phi) + eps**2 * (grid.K2 ** alpha) * phihat
        fhat = -phihat + grid.K2 * muhat
        return np.real(IFFT(fhat))
    return forcing
